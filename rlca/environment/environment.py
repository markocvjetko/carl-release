from abc import abstractmethod

import torch
from rlca.automata.automaton import Automaton


class Environment:
    """
    Base environment class for reinforcement learning experiments with cellular automata. 
    Follows the Gymnasium API, but doesn't enforce numpy arrays.
    """

    def __init__(self, automaton: Automaton, batch_size=1, max_steps=50):
        

        self.device = automaton.device
        self.dtype = automaton.dtype
        self.state = None
        self.automaton = automaton
        self.automaton_steps = 1
        self.return_intermediate_states = False
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.current_step = 0
        self.done = torch.zeros(self.batch_size, device=self.device, dtype=torch.bool)


    def observation_space(self):
        raise NotImplementedError
        
    def action_space(self):
        raise NotImplementedError

    def reset(self):
        self.state = self.automaton.init_state(batch_size=self.batch_size)    
        self.current_step = 0
        self.done *= False
        state_dict = {
            "state": self.state,
        }
        return state_dict, {}



    def _evolve_automaton(self, state):

        intermediate_states = []
        for _ in range(self.automaton_steps):
            intermediate_state = self.automaton.step(state)
            intermediate_states.append(intermediate_state)
        
        return intermediate_states[-1], intermediate_states

    
    def _apply_action(self, action):
        raise NotImplementedError


    def _compute_reward(self, state):
        raise NotImplementedError


    def step(self, action):
        """
        A skeleton of the typical step method. The action modifies the automaton's state,
        (e.g. removing or adding alive cells), then the automaton is evolved for a number of steps.
        Depending on the reward function, logging, stochasticity, etc, the method will differ.
        """
        
        self.state = self._apply_action(self.state, action)
        #self.state, _ = self._evolve_automaton(self.state)
        reward = self._compute_reward(self.state)

        self.current_step += 1
        self.done = (self.current_step >= self.max_steps) | self.done

        state_dict = {
            "state": self.state,
        }
        info_dict = {}

        return state_dict, reward, self.done, info_dict

    def render(self, return_first=True):
        return self.automaton.draw(self.state, return_first)

