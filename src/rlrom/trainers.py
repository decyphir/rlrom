# Generic stuff
import numpy as np
import os
import copy #for deep copy of dicts (*not* default !)
import datetime
import torch as th
#import functools

# Gym and sb3 stuff
from stable_baselines3 import PPO,A2C,SAC,TD3,DQN,DDPG
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from gymnasium.wrappers import FlattenObservation

from mo_gymnasium.wrappers.vector import MOSyncVectorEnv, MORecordEpisodeStatistics

# rlrom stuff
from rlrom.testers import RLTester
import rlrom.utils as rlu
from rlrom.utils import policy_cfg2kargs
from rlrom.wrappers.spec_wrapper import wrap_env_specs

def make_env_train(cfg):

    custom_make_env = rlu.custom_env_factory(cfg, 'make_env_train')
    if custom_make_env is not None:
      # recover and execute the make_env_train custom function      
      env = custom_make_env(cfg)      
    else:  
      # default
      env = rlu.make_env_from_cfg(cfg, render_mode=None)
              
    env = wrap_env_specs(env, cfg)
            
    return env

def make_vec_envs(cfg, n_envs=8, use_subproc=False):
    """
    Create a vectorized environment with n_envs copies of make_env_train(cfg).
    Works for STL + RM wrappers.
    TODO: make that an option ? not fully compatible with Gymnasium, more like Gym 0.21 or 0.26
    see  https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html
    """
    def _make_env_fn():
        def _init():
            return make_env_train(cfg)
        return _init

    env_fns = [_make_env_fn() for _ in range(n_envs)]
    
    if n_envs == 1:
        # Just return a single env (not vectorized)
        env = make_env_train(cfg)
        env = VecMonitor(DummyVecEnv([lambda: env]))  # Wrap single env for logging
        return env
    else:
        vec_env_cls = SubprocVecEnv if use_subproc else DummyVecEnv
        vec_env = vec_env_cls(env_fns)
        vec_env = VecMonitor(vec_env) 
        return vec_env

def save_model_file(model, model_root):
  """Save `model` under `model_root`: sb3 adds .zip, morl-baselines adds .pth."""
  if rlu.is_morl_model(model):
    morl_name = rlu.morl_model_path(model_root)
    model.save(os.path.dirname(morl_name), os.path.basename(morl_name))
    return morl_name
  model.save(model_root)
  return model_root + '.zip'


def evaluate_and_save(model, cfg, chkpt_dir, step, logger=None):
  """Evaluate `model` at `step` and write res_step_<step>.yml.

  Shared by RlromCallback (sb3) and the morl-baselines chunked training loop.
  The evaluation overrides cfg_test with cfg_train.eval when that section
  exists, otherwise the cfg's own cfg_test is used. `logger` is an optional
  sb3 logger to also record the metrics to (tensorboard); MORL runs pass None.
  """
  cfg_eval = copy.deepcopy(cfg)
  cfg_train = cfg_eval.get('cfg_train') or {}
  if cfg_train.get('eval') is not None:
    cfg_eval['cfg_test'] = cfg_train['eval']

  tester = RLTester(cfg_eval)
  tester.model = model
  Tres = tester.run_cfg_test(reload_model=False)

  res_all_ep = Tres['res_all_ep']
  if logger is not None:
    for metric_name, metric_value in res_all_ep['basics'].items():
      log_name = 'basics/'+metric_name
      logger.record(log_name, metric_value)

    if 'eval_formula' in res_all_ep:
      for f_name, f_value in res_all_ep['eval_formulas'].items():
        for metric_name, metric_value in f_value.items():
          log_name = 'eval_f/'+f_name+'/'+metric_name
          logger.record(log_name, metric_value)
    if 'reward_formulas' in res_all_ep:
      for f_name, f_value in res_all_ep['reward_formulas'].items():
        for metric_name, metric_value in f_value.items():
          log_name = 'rew_f/'+f_name+'/'+metric_name
          logger.record(log_name, metric_value)

  tester.print_res_all_ep(Tres)

  Tres.pop('episodes',[]) # TODO make a more generic save result thing, with options to keep episodes maybe
  res_filename = os.path.join(chkpt_dir, 'res_step_'+str(step)+'.yml')
  print(f'saving test results to {res_filename}...')
  try:
    with open(res_filename,'w') as f:
       rlu.yaml.dump(Tres, f)
  except Exception as e:
    print(f"Could not save test results to {res_filename}: {e}")
  return Tres


class RlromCallback(BaseCallback):
  def __init__(self, verbose=0, cfg_main=dict(), chkpt_dir='', cfg_name=''):
    super().__init__(verbose)
    self.cfg = rlu.set_rec_cfg_field(copy.deepcopy(cfg_main),render_mode=None)
    
    cfg_train = cfg_main.get('cfg_train')
    self.n_envs = int(cfg_train.get('n_envs',1))
    self.eval_freq = int(cfg_train.get('eval_freq', 1000))//self.n_envs        
    self.chkpt_dir = chkpt_dir
    self.chkpt_model_root_name = os.path.join(chkpt_dir, 'model_step_')
    
    cfg_filename= os.path.join(self.chkpt_dir,'cfg0.yml')
    
    print(f'n_envs: {self.n_envs}, Eval freq: {self.eval_freq}, Checkpoints folder: {self.chkpt_dir}')
    print(f'Saving configuration file to {cfg_filename}')
    
    try:
      with open(cfg_filename,'w') as f:
           rlu.yaml.dump(self.cfg, f)
    except Exception as e:
      print(f"Could not save configuration file: {e}")


  def _on_step(self):
    #print("step:", self.n_calls)
    if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
      self.eval_and_save_model()           
    return True
    
  def  eval_and_save_model(self):
    step = self.n_calls*self.n_envs
    model_root = self.chkpt_model_root_name+str(step)
    print(f'saving model to {model_root}...')
    save_model_file(self.model, model_root)
    return evaluate_and_save(self.model, self.cfg, self.chkpt_dir, step, logger=self.logger)

  def _on_training_end(self):
    self.eval_and_save_model()
    return super()._on_training_end()

class RLTrainer:
  def __init__(self, cfg):    
    self.cfg = rlu.load_cfg(cfg)    
    self.cfg_train = self.cfg.get('cfg_train', {})
    self.model_use_specs = self.cfg.get('model_use_specs', False)
    self.env_name = self.cfg.get('env_name')
    self.model_name = self.cfg.get('model_name')
    if self.model_name is None:
      raise ValueError("model_name must be provided in the top-level configuration")
    #self.make_env=functools.partial(make_vec_envs, cfg, n_envs=8, use_subproc=False)#lambda: make_vec_envs(cfg, n_envs=2, use_subproc=True) #make_env_train(self.cfg)
    self.make_env= lambda: make_env_train(self.cfg)
    self.model = None
    
  def train(self):

    # Torch defaults to one thread per core, which makes the small MLPs sb3
    # trains contend against themselves: on a 24-core box an update went from
    # 2.7 ms (4 threads) to over 45 ms, an 18x slowdown. The optimum depends on
    # how many runs share the machine, so it belongs to the config.
    n_threads = self.cfg_train.get('torch_num_threads')
    if n_threads is not None:
      th.set_num_threads(int(n_threads))

    cfg_algo = self.cfg_train.get('algo')    
    
    if cfg_algo is not None:       
      has_cfg_specs = 'cfg_specs' in self.cfg
      if has_cfg_specs:
        s = self.cfg.get('cfg_specs')        
        has_cfg_specs = s != None
    
    # setup folder for checkpoints and saving the cfg
    chkpt_dir, cfg_name = self.set_checkpoint_dir()

    callbacks = CallbackList([        
        RlromCallback(verbose=1, cfg_main=self.cfg, chkpt_dir=chkpt_dir, cfg_name=cfg_name)        
          ])
       
    model = self.init_rl_algo(cfg_algo) if self.model is None else self.model

    # Training          
    total_timesteps = int(self.cfg_train.get('total_timesteps',1000))
    progress_bar = self.cfg_train.get('progress_bar',True)    
    tb_prefix =  rlu.add_now_suffix(self.model_name)

    # algo_train_kwargs contains algorithm-specific configurations that are only
    # used when calling train(); these are used heavily in morl-baselines
    algo_train_kwargs = self.cfg_train.get('train_kwargs', {})
    if "ref_point" in algo_train_kwargs:
      algo_train_kwargs["ref_point"] = np.asarray(algo_train_kwargs["ref_point"])

    # Train the agent: Method is "learn" or "train" depending on whether it's a
    # SB3 or morl-baselines model
    assert hasattr(model, "learn") or hasattr(model, "train")
    if hasattr(model, "learn"):
      model.learn(
        total_timesteps = total_timesteps,
        callback = callbacks,
        tb_log_name = tb_prefix,
        progress_bar= progress_bar,
      )
    else:
      # morl-baselines trains through its own train() loop with no callback
      # hook: call it in eval_freq chunks and run the same save/evaluate helpers
      # as RlromCallback between chunks. global_step, replay buffer and
      # optimizers persist across chunks; train() calls env.reset() on entry,
      # so the in-progress episode is dropped at each chunk boundary.
      n_envs = max(1, int(self.cfg_train.get('n_envs', 1)))
      eval_freq = int(self.cfg_train.get('eval_freq', 1000)) // n_envs
      eval_cfg = rlu.set_rec_cfg_field(copy.deepcopy(self.cfg), render_mode=None)
      eval_env = self.make_env()
      remaining = total_timesteps
      while remaining > 0:
        chunk = min(eval_freq, remaining) if eval_freq > 0 else remaining
        model.train(
          total_timesteps = chunk,
          eval_env = eval_env,
          **algo_train_kwargs
        )
        remaining -= chunk
        if eval_freq > 0:
          step = total_timesteps - remaining
          model_root = os.path.join(chkpt_dir, 'model_step_'+str(step))
          print(f'saving model to {model_root}...')
          save_model_file(model, model_root)
          evaluate_and_save(model, eval_cfg, chkpt_dir, step)
    
    # Saving the agent
    self.save_model()

    return model

  def _write_cfg(self, cfg_name):
    try:
      with open(cfg_name,'w') as f:
           rlu.yaml.dump(self.cfg, f)
    except Exception as e:
      print(f"Could not save configuration file: {e}")

  def save_model(self,path=None):
    model_name, cfg_name = rlu.get_model_fullpath(self.cfg)

    # morl-baselines policies save a state dict, not an sb3 .zip: write
    # models/<name>.pth next to the .yml that records the ctor kwargs.
    if rlu.is_morl_model(self.model):
      morl_name = rlu.morl_model_path(model_name)
      for f in (morl_name, cfg_name):
        if os.path.islink(f) or os.path.exists(f):
          os.remove(f)
      print(f'saving model to {morl_name} trained with cfg {cfg_name}')
      try:
        self.model.save(os.path.dirname(morl_name), os.path.basename(morl_name))
        self._write_cfg(cfg_name)
      except Exception as e:
        print(f"Could not save model: {e}")
      return

    if os.path.islink(model_name) or os.path.exists(model_name):
      os.remove(model_name)
    if os.path.islink(cfg_name) or os.path.exists(cfg_name):
      os.remove(cfg_name)
  
    print(f'saving model to {model_name} trained with cfg {cfg_name}')
    try:
      #self.model.save(f"{model_name}_{datetime.datetime.now():%Y-%m-%d_%H:%M:%S}")
      self.model.save(model_name)
      self._write_cfg(cfg_name)
    except Exception as e:
      print(f"Could not save model: {e}")

  def set_checkpoint_dir(self):
    cfg= self.cfg
    model_full_path, cfg_name = rlu.get_model_fullpath(cfg)    
    chkpt_dir_root = os.path.splitext(model_full_path)[0]        
    chkpt_dir_root = rlu.add_now_suffix(chkpt_dir_root)
    i = -1
    chkpt_dir_exists = True        
    while chkpt_dir_exists:
        i = i+1    
        chkpt_dir = chkpt_dir_root+'__training'+str(i)
        chkpt_dir_exists = os.path.exists(chkpt_dir)
        if chkpt_dir_exists is True:
          is_empty = not any(os.scandir(chkpt_dir))
          if is_empty is True:
            print(f'using empty folder for checkpoints: {chkpt_dir}')
            break
        else:
          print(f'creating folder for checkpoints: {chkpt_dir}')
          os.makedirs(chkpt_dir) # TODO catch exception if problem writing this folder    
    
    cfg_name = os.path.join(chkpt_dir,'cfg0.yml')    
    return chkpt_dir, cfg_name

  def init_rl_algo(self, cfg_algo_name: dict):
    algo_name = None
    for name in rlu.ALGO_NAMES_CLASSES:
      if name in cfg_algo_name:
        algo_name = name
        break
    if algo_name is None:
      if cfg_algo_name:
        known = sorted(rlu.ALGO_NAMES_CLASSES)
        unknown = [k for k in cfg_algo_name if k not in rlu.ALGO_NAMES_CLASSES]
        raise ValueError(
          f"Unknown or unavailable RL algo {unknown}. Available: {known}. "
          "MORL/JAX algos need the 'morl'/'jax' extras (uv sync --extra morl --extra jax)."
        )
      return None
    cfg_rl_algo = {}

    # Get options  
    cfg_algo0 = self.cfg_train.get('algo')
    cfg_algo  = cfg_algo0.copy()   
    if cfg_algo.get(algo_name) is not None:                     
      cfg_rl_algo = copy.deepcopy(cfg_algo.get(algo_name))

    env = self.make_env()        
    try: 
      is_multiobjective = env.get_wrapper_attr("multi_objective")
    except:
      is_multiobjective = False # likely env is vanilla, not wrapped

    # Close the probe env before the real one is built. Some backends (MetaDrive)
    # allow only one live engine per process, so leaking this one would make the
    # training env / in-process eval fail with "engine already initialized".
    try:
      env.close()
    except Exception:
      pass
    del env

    # Policy     
    if 'policy' not in cfg_rl_algo and not is_multiobjective: # TODO: Handle multiobjective policy
      cfg_rl_algo['policy']= 'MlpPolicy'

    if 'policy_kwargs' in cfg_rl_algo:
      print('Reading policy_kwargs')
      cfg_rl_algo['policy_kwargs']= policy_cfg2kargs(cfg_rl_algo['policy_kwargs'])
    
    # Environments
    n_envs = int(self.cfg_train.get('n_envs',1))
    if n_envs>1 and not is_multiobjective: # TODO: Handle multiobjective vector envs, see MOSyncVectorEnv
       env = make_vec_env(self.make_env, n_envs=n_envs, vec_env_cls=SubprocVecEnv)    
    else:
       env = self.make_env()

    # action noise is declared in the config but has to be sized to the env
    if cfg_rl_algo.get('action_noise') is not None:
      n_actions = int(np.prod(env.action_space.shape))
      cfg_rl_algo['action_noise'] = rlu.action_noise_from_cfg(
          cfg_rl_algo['action_noise'], n_actions)

    algo_class = rlu.ALGO_NAMES_CLASSES[algo_name]
    self.model= algo_class(env=env, **rlu.morl_ctor_kwargs(cfg_rl_algo))

    return self.model
  

