from agents.csf import CSFAgent
from agents.csf_ppo import CSFPPOAgent
from agents.fql import FQLAgent
from agents.ifql import IFQLAgent
from agents.iql import IQLAgent
from agents.metra import METRAAgent
from agents.ppo import PPOAgent
from agents.rebrac import ReBRACAgent
from agents.sac import SACAgent

agents = dict(
    csf=CSFAgent,
    csf_ppo=CSFPPOAgent,
    fql=FQLAgent,
    ifql=IFQLAgent,
    iql=IQLAgent,
    metra=METRAAgent,
    ppo=PPOAgent,
    rebrac=ReBRACAgent,
    sac=SACAgent,
)
