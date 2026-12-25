"""One virtual intraday position. Deny by default. No order routing or credential access."""
import math
from dataclasses import dataclass
from types import MappingProxyType
from .core import ROOT,read,require
POLICY=MappingProxyType(read(ROOT/'profiles/risk.json'))

def contract(c):
    return (c['trade_mode']=='OFFLINE_SIMULATION_ONLY' and c['assumptions_only'] and
        0<c['single_loss']<=.0025 and 0<c['daily_loss']<=.005 and 0<c['weekly_loss']<=.0125 and
        0<c['open_risk']<=.005 and 0<c['drawdown_halt']<=.05 and
        0<c['notional_cap']<1 and c['margin_fraction']>=1. and
        min(c['lot_step'],c['usd_per_point'],c['minimum_units'],c['stop_fraction'])>0 and
        min(c['gap_fraction'],c['commission_per_unit_per_side'],c['slippage_points_per_side'],c['fx_cost_fraction'])>=0)

@dataclass(frozen=True)
class Size:
    state:str
    qty:float=0.
    planned:float=0.
    notional:float=0.
    stop_points:float=0.
    limit:float=0.

class Guardian:
    def __init__(self):
        require(contract(POLICY),'LIMITS')
        self.equity=POLICY['capital_pln']
        self.peak=self.equity
        self.last=None
        self.week=None
        self.week_loss=0.
        self.day_loss=0.
        self.locked=False
        self.pending=None
        self.seen=set()
        self.cap_after_loss=math.inf

    def begin(self,day):
        if self.last is not None and day<=self.last:raise ValueError('NON_MONOTONIC_DAY')
        if self.pending is not None:self.locked=True
        week=tuple(day.isocalendar()[:2])
        if week!=self.week:
            self.week_loss=0.
            self.week=week
        self.last=day
        self.day_loss=0.

    def size(self,mid,spread,fx,slip,fee,enabled=True,reconciled=True,healthy=True,option_premium=None):
        k=POLICY;e=self.equity
        if self.last is None or self.locked or self.pending is not None:return Size('BLOCKED')
        if not reconciled or not healthy:return Size('UNCONFIRMED')
        if not enabled:return Size('ABSTAIN')
        if not all(math.isfinite(z) for z in [mid,spread,fx,slip,fee,e]) or min(mid,fx,e)<=0 or min(spread,slip,fee)<0:
            return Size('DATA_UNAVAILABLE')
        if spread>k['max_entry_spread_points']:return Size('SPREAD_VETO')
        if e<=self.peak*(1.-k['drawdown_halt']):
            self.locked=True;return Size('HALTED_DD')
        cap=min(e*k['single_loss'],e*k['daily_loss']-self.day_loss,
                e*k['weekly_loss']-self.week_loss,e*k['open_risk'],self.cap_after_loss)
        if cap<=0:return Size('RISK_VETO')
        stop=mid*k['stop_fraction']
        if option_premium is None:
            unit=(stop+spread+2.*slip+mid*k['gap_fraction'])*k['usd_per_point']+2.*fee
        else:
            if not math.isfinite(option_premium) or option_premium<=0:return Size('INVALID_PREMIUM')
            unit=option_premium+2.*fee+(spread+2.*slip)*k['usd_per_point']
        risk=unit*fx*(1.+k['fx_cost_fraction'])
        face=(mid+spread*.5+slip)*fx*k['usd_per_point']
        required=face*max(1.,k['margin_fraction'])
        qty=math.floor(min(cap/risk,e*k['notional_cap']/required)/k['lot_step'])*k['lot_step']
        if qty<k['minimum_units']:return Size('MINIMUM_VETO')
        require(qty*risk<=cap+1e-8 and qty*required<e,'MAX_SIZE')
        return Size('READY',qty,qty*risk,qty*face,stop,cap)

    def opened(self,trade,size):
        require(not self.locked and trade not in self.seen and self.pending is None and size.state=='READY','DUPLICATE_OR_INVALID')
        self.seen.add(trade)
        self.pending=(trade,size)

    def settle(self,trade,pnl,confirmed=True):
        if self.pending is None or self.pending[0]!=trade or not confirmed or not math.isfinite(pnl):
            self.locked=True;return False
        trade,size=self.pending
        self.pending=None
        self.day_loss+=max(-pnl,0.)
        self.week_loss+=max(-pnl,0.)
        self.equity+=pnl
        self.cap_after_loss=size.planned if pnl<0 else math.inf
        self.peak=max(self.peak,self.equity)
        self.locked|=self.equity<=self.peak*(1.-POLICY['drawdown_halt'])
        return True

    def adverse(self,open_loss):
        if self.equity-max(0.,open_loss)<=self.peak*(1.-POLICY['drawdown_halt']):
            self.locked=True

