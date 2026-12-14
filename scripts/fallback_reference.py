"""Paper 2 Algorithm 2 transaction; deliberately outside main fixed-budget flow."""
from copy import deepcopy
from collections.abc import Callable
import torch

def fallback_reference(model: torch.nn.Module,train_one_epoch: Callable,
                       validation: Callable,epochs: int,previous_rates: torch.Tensor,
                       current_rates: torch.Tensor,gamma: float,
                       fixed_budget: bool=True) -> dict:
    """Save pre-fallback model; recover or restore and halve rate changes.

    Caller supplies a documented conservative learning rate in train_one_epoch.
    Validation returns a fraction accuracy; no test data may be used.
    Gamma halving follows accompanying prose. No optimizer state survives return;
    callers must rebuild it because recovery/rollback is a transaction.
    """
    if fixed_budget:
        return {'triggered':False,'reason':'fixed-budget prohibits extra epochs','extra_epochs':0,'rates':current_rates.clone(),'gamma':gamma}
    if epochs<1:raise ValueError('Fallback requires at least one permitted epoch')
    before=deepcopy(model.state_dict());before_val=float(validation(model));history=[]
    for epoch in range(epochs):
        train_one_epoch(model);value=float(validation(model));history.append(value)
        if value>before_val:
            return {'triggered':True,'recovered':True,'extra_epochs':epoch+1,'rates':current_rates.clone(),'gamma':gamma/2,'validation_history':history,'pre_fallback_accuracy':before_val}
    model.load_state_dict(before)
    rates=previous_rates+(current_rates-previous_rates)/2
    return {'triggered':True,'recovered':False,'extra_epochs':epochs,'rates':rates,'gamma':gamma/2,'validation_history':history,'pre_fallback_accuracy':before_val,'rollback':'pre-fallback weights and masks (same architecture)'}
