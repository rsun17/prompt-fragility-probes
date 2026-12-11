"""Release unused MPS buffers without altering token sampling or live tensors."""
from contextlib import contextmanager
import gc
import time

GIB=1024**3
RELEASE_AT=10*GIB
MAX_AFTER_RELEASE=12*GIB
CHECK_EVERY_TOKENS=32


class CacheGuard:
    def __init__(self,torch):
        self.torch=torch;self.events=[];self.checks=0

    def snapshot(self):
        return {'tensor_bytes':int(self.torch.mps.current_allocated_memory()),
                'driver_bytes':int(self.torch.mps.driver_allocated_memory())}

    def release(self,reason):
        t=self.torch;t.mps.synchronize()
        cpu=t.get_rng_state().clone();mps=t.mps.get_rng_state().clone()
        before=self.snapshot();start=time.monotonic()
        gc.collect();t.mps.empty_cache();t.mps.synchronize()
        after=self.snapshot()
        unchanged=bool(t.equal(cpu,t.get_rng_state()) and t.equal(mps,t.mps.get_rng_state()))
        event={'reason':reason,'before':before,'after':after,'elapsed_s':time.monotonic()-start,
               'rng_unchanged':unchanged}
        self.events.append(event)
        if not unchanged:raise RuntimeError('Cache cleanup changed RNG state')
        if after['driver_bytes']>MAX_AFTER_RELEASE:
            raise RuntimeError('MPS memory remains above the per-worker safety limit after releasing unused buffers')
        return event

    @contextmanager
    def hooked(self,model):
        from transformers import StoppingCriteria,StoppingCriteriaList
        guard=self
        class Cleanup(StoppingCriteria):
            def __init__(self):self.tokens=0
            def __call__(self,input_ids,scores,**kwargs):
                self.tokens+=1
                if self.tokens%CHECK_EVERY_TOKENS==0:
                    guard.checks+=1
                    if guard.torch.mps.driver_allocated_memory()>RELEASE_AT:
                        guard.release('generation_token_'+str(self.tokens))
                return False
        original=model.generate;had='generate' in model.__dict__;instance=model.__dict__.get('generate')
        def wrapped(**kwargs):
            forwarded=dict(kwargs)
            forwarded['stopping_criteria']=StoppingCriteriaList([*kwargs.get('stopping_criteria',[]),Cleanup()])
            return original(**forwarded)
        model.generate=wrapped
        try:yield
        finally:
            if had:model.generate=instance
            else:del model.generate
