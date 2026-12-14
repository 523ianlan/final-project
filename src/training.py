"""Validation-selected dense training and fixed-budget final-checkpoint fine-tuning."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import pandas as pd
import torch
from src.utils import save_model

@torch.inference_mode()
def evaluate(model: torch.nn.Module,xy: tuple,batch_size: int=1000) -> dict:
    model.eval();x,y=xy;pred=[];loss=0.
    for a in range(0,len(y),batch_size):
        z=model(x[a:a+batch_size]);loss+=float(torch.nn.functional.cross_entropy(z,y[a:a+batch_size],reduction='sum'))
        pred.append(z.argmax(1))
    pred=torch.cat(pred);correct=int((pred==y).sum())
    return {'accuracy':correct/len(y),'cross_entropy':loss/len(y),'correct_count':correct,'sample_count':len(y),'predictions':pred.cpu().numpy()}

def train(model: torch.nn.Module,data: dict,epochs: int,lr: float,batch_size: int,seed: int,
          out: Path,baseline: bool=False,reset_every: int=2,step_size: int=7,gamma: float=.5) -> tuple:
    """All optimizers see only training labels; selection sees validation labels."""
    out.mkdir(parents=True,exist_ok=True);x,y=data['train'];hist=[];best=-1.;best_state=None;t0=perf_counter()
    gen=torch.Generator(device=x.device).manual_seed(seed)
    optimizer=None
    for epoch in range(epochs):
        if optimizer is None or (not baseline and epoch%reset_every==0):
            optimizer=torch.optim.Adam(model.parameters(),lr=lr)
            if not baseline:gen.manual_seed(seed+epoch//reset_every)
        if baseline:
            for group in optimizer.param_groups:group['lr']=lr*gamma**(epoch//step_size)
        model.train();idx=torch.randperm(len(y),generator=gen,device=x.device);loss_sum=torch.zeros((),device=x.device);correct=torch.zeros((),device=x.device);start=perf_counter()
        for a in range(0,len(y),batch_size):
            take=idx[a:a+batch_size];optimizer.zero_grad(set_to_none=True);z=model(x[take]);loss=torch.nn.functional.cross_entropy(z,y[take]);loss.backward();optimizer.step()
            loss_sum+=loss.detach()*len(take);correct+=(z.detach().argmax(1)==y[take]).sum()
        val=evaluate(model,data['validation'])
        row={'epoch':epoch+1,'train_loss':float(loss_sum)/len(y),'train_accuracy':float(correct)/len(y),'validation_loss':val['cross_entropy'],'validation_accuracy':val['accuracy'],'learning_rate':optimizer.param_groups[0]['lr'],'seconds':perf_counter()-start}
        hist.append(row);pd.DataFrame(hist).to_csv(out/'training_history.csv',index=False)
        save_model(out/'last.pt',model,{'epoch':epoch+1})
        if val['accuracy']>best:
            best=val['accuracy'];best_state=deepcopy(model.state_dict());save_model(out/'best_validation.pt',model,{'epoch':epoch+1})
        print(f'{out}: epoch {epoch+1}/{epochs} val={best:.4f} time={row["seconds"]:.1f}s',flush=True)
    if baseline:model.load_state_dict(best_state)
    return model,{'ft_seconds':perf_counter()-t0,'epochs':epochs,'best_validation_accuracy':best,'selection':'best_validation' if baseline else 'final_epoch'}
