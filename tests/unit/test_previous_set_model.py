"""Permutation invariance, parameter parity and deterministic CPU behavior."""
import numpy as np
import pytest
torch=pytest.importorskip('torch')

from credit_risk.experiments.previous_set_model import PreviousDeepSets,make_model,parameter_count,seed_everything
from credit_risk.experiments.previous_set_experiment import ExperimentConfig,gain_decision,select_candidate,acceptance
from credit_risk.experiments.previous_set_data import CATEGORICAL,BOOLEAN


@pytest.mark.parametrize('width,dropout',[(32,0),(32,.1),(64,0),(64,.1)])
def test_budget_is_matched_within_two_percent(width,dropout):
    prep={'vocabulary':{p:['a','b'] for p in CATEGORICAL+BOOLEAN}}
    b=make_model('B',dict(width=width,dropout=dropout),prep)
    c=make_model('C',dict(width=width,dropout=dropout),prep)
    assert abs(parameter_count(b)/parameter_count(c)-1)<.02


def test_permutation_and_padding_invariance_including_empty_sets():
    seed_everything(42)
    model=PreviousDeepSets([4]*6).eval()
    x=torch.randn(3,4,10);cat=torch.randint(0,4,(3,4,6))
    mask=torch.tensor([[True,True,True,False],[True,False,False,False],[False]*4])
    count=mask.sum(1).float()
    permutation=torch.tensor([3,2,0,1])
    with torch.no_grad():
        before=model(x,cat,mask,count)
        permuted=model(x[:,permutation],cat[:,permutation],mask[:,permutation],count)
        padded=model(torch.cat([x,torch.randn(3,5,10)],1),torch.cat([cat,torch.randint(0,4,(3,5,6))],1),
                     torch.cat([mask,torch.zeros(3,5,dtype=torch.bool)],1),count)
    torch.testing.assert_close(before,permuted,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(before,padded,rtol=1e-6,atol=1e-6)
    assert torch.isfinite(before).all()


def test_empty_set_loss_and_gradient_are_finite():
    model=PreviousDeepSets([3]*6)
    score=model(torch.zeros(2,1,10),torch.zeros(2,1,6,dtype=torch.long),
                torch.zeros(2,1,dtype=torch.bool),torch.zeros(2))
    loss=torch.nn.functional.binary_cross_entropy_with_logits(score,torch.tensor([0.,1.]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_cpu_initialization_is_reproducible():
    seed_everything(42);first=PreviousDeepSets([3]*6)
    seed_everything(42);second=PreviousDeepSets([3]*6)
    assert all(torch.equal(a,b) for a,b in zip(first.parameters(),second.parameters()))


@pytest.mark.parametrize('auc,ap,brier,passed',[(.71,.11,.02,True),(.704,.11,.02,False),
    (.71,.104,.02,False),(.71,.11,.022,False)])
def test_acceptance_requires_both_discrimination_gains_and_calibration_guard(auc,ap,brier,passed):
    c=dict(status='RELIABLE',roc_auc=.7,average_precision=.1,brier_score=.02,log_loss=.1)
    b=dict(status='RELIABLE',roc_auc=auc,average_precision=ap,brier_score=brier,log_loss=.1)
    assert gain_decision(b,c,ExperimentConfig())['pass_criteria'] is passed


def test_insufficient_segments_do_not_pass_acceptance():
    assert not gain_decision({'status':'INSUFFICIENT_SAMPLE'},{'status':'RELIABLE'},ExperimentConfig())['pass_criteria']


def test_selection_uses_validation_metrics_then_simplicity_only():
    candidates=[dict(parameters=100,configuration={'dropout':0},metrics={'PR_AUC':.2,'ROC_AUC':.7}),
        dict(parameters=200,configuration={'dropout':.1},metrics={'PR_AUC':.201,'ROC_AUC':.701})]
    assert select_candidate(candidates,ExperimentConfig()) is candidates[0]


@pytest.mark.parametrize('winning_seeds,segment,expected',[
    ((42,43),'OVERALL',True),((42,43),'8+',True),((42,),'OVERALL',False),((),'8+',False),
])
def test_hybrid_requires_predefined_representation_gains_with_seed_stability(winning_seeds,segment,expected):
    rows=[]
    for seed in (42,43,44):
        for group in ('OVERALL','8+'):
            for model in ('A','B','C'):
                won=model=='B' and seed in winning_seeds and group==segment
                rows.append(dict(seed=seed,segment=group,model=model,status='RELIABLE',
                    roc_auc=.72 if won else .7,average_precision=.12 if won else .1,
                    brier_score=.02,log_loss=.1))
    result=acceptance(rows,ExperimentConfig())
    assert (result['hybrid_recommendation']=='CONDITIONAL_FUTURE_RESEARCH') is expected
    assert result['scope']=='VALIDATION_ONLY'
    assert result['test_may_not_change_this_decision'] is True
