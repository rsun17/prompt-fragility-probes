"""CPU-only cache-guard fixtures, including exact sampled-token equality."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch

spec=importlib.util.spec_from_file_location('guard_fixture',Path(__file__).with_name('mps_cache_guard.py'))
G=importlib.util.module_from_spec(spec);spec.loader.exec_module(G)


class FakeMPS:
    def __init__(self):self.driver=11*G.GIB;self.releases=0;self.state=torch.tensor([1,2,3],dtype=torch.uint8)
    def get_rng_state(self):return self.state
    def synchronize(self):pass
    def current_allocated_memory(self):return 6*G.GIB
    def driver_allocated_memory(self):return self.driver
    def empty_cache(self):self.releases+=1;self.driver=7*G.GIB


def fake_torch(mps):
    return SimpleNamespace(mps=mps,get_rng_state=torch.get_rng_state,equal=torch.equal)


def test_only_unused_driver_memory_is_released_and_rng_preserved():
    mps=FakeMPS();guard=G.CacheGuard(fake_torch(mps));before=torch.get_rng_state().clone()
    event=guard.release('fixture')
    assert event['rng_unchanged'] and torch.equal(before,torch.get_rng_state())
    assert event['after']['tensor_bytes']==event['before']['tensor_bytes']==6*G.GIB
    assert event['after']['driver_bytes']==7*G.GIB and mps.releases==1


def test_rng_change_and_unreleased_memory_are_fatal():
    mps=FakeMPS();guard=G.CacheGuard(fake_torch(mps))
    with patch.object(mps,'empty_cache',side_effect=lambda:mps.state.add_(1)):
        with pytest.raises(RuntimeError,match='RNG state'):guard.release('fixture')
    with patch.object(mps,'empty_cache',side_effect=lambda:setattr(mps,'driver',13*G.GIB)):
        with pytest.raises(RuntimeError,match='safety limit'):guard.release('fixture')


def test_existing_stopping_rule_and_every_sampling_parameter_are_preserved():
    seen={};existing=lambda *a,**k:False
    class Model:
        def generate(self,**kwargs):seen.update(kwargs);return 'result'
    model=Model();guard=G.CacheGuard(fake_torch(FakeMPS()))
    kwargs={'do_sample':True,'temperature':.7,'top_p':1.,'top_k':0,'max_new_tokens':1024,
            'num_beams':1,'repetition_penalty':1.,'stopping_criteria':[existing]}
    with guard.hooked(model):
        assert model.generate(**kwargs)=='result'
        assert seen['stopping_criteria'][0] is existing
        for k in kwargs:
            if k!='stopping_criteria':assert seen[k]==kwargs[k]
        hook=seen['stopping_criteria'][1]
        for _ in range(32):assert hook(None,None) is False
        assert guard.checks==1 and len(guard.events)==1
    assert 'generate' not in model.__dict__ and kwargs['stopping_criteria']==[existing]


def test_original_generate_is_restored_after_failure():
    class Model:
        def generate(self,**kwargs):raise ValueError('fixture failure')
    model=Model();original=model.generate;model.generate=original
    with pytest.raises(ValueError):
        with G.CacheGuard(fake_torch(FakeMPS())).hooked(model):model.generate()
    assert model.generate is original


def test_tiny_cpu_sampler_retains_exact_tokens_when_cleanup_triggers():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(132)
    config=Qwen2Config(vocab_size=31,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                      num_attention_heads=2,num_key_value_heads=2,eos_token_id=None,pad_token_id=0,
                      attention_dropout=0.)
    model=Qwen2ForCausalLM(config).eval()
    options={'input_ids':torch.tensor([[1,2,3]]),'attention_mask':torch.ones((1,3),dtype=torch.long),
             'do_sample':True,'temperature':.7,'top_p':1.,'top_k':0,'max_new_tokens':40,
             'eos_token_id':None,'pad_token_id':0}
    with torch.inference_mode():
        torch.manual_seed(812);reference=model.generate(**options)
        guard=G.CacheGuard(fake_torch(FakeMPS()))
        torch.manual_seed(812)
        with guard.hooked(model):actual=model.generate(**options)
    assert torch.equal(reference,actual) and len(guard.events)==1 and guard.events[0]['rng_unchanged']
