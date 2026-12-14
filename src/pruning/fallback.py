"""Explicit optional fallback policy; fixed-budget experiments prohibit recovery."""
from copy import deepcopy
from src.pruning.dynamic import feedback

def fallback(previous_model,current_model,previous_accuracy: float,current_accuracy: float,
             factors: tuple,gamma: float,fixed_budget: bool=True) -> dict:
    """Interpret >2 percentage-point drop as fallback; rollback is an assumption.

The paper specifies coefficient updates and gamma halving, but not an unambiguous
weight/mask restoration transaction. Rollback policy is explicitly ADAPTED.
It is never used in the primary fixed-width comparison.
"""
    trigger=previous_accuracy-current_accuracy>.02
    if not trigger or fixed_budget:
        return {'model':current_model,'factors':factors,'gamma':gamma,'triggered':False,'blocked_by_budget':trigger and fixed_budget,'extra_epochs':0}
    factors,delta=feedback(previous_accuracy,current_accuracy,factors,gamma)
    return {'model':deepcopy(previous_model),'factors':factors,'gamma':gamma/2,'triggered':True,'blocked_by_budget':False,'delta':delta,'extra_epochs':0,'fidelity':'ADAPTED rollback; not a uniquely specified original routine'}
