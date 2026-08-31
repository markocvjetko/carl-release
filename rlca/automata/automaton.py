


class Automaton:
    """
    The base class for all cellular automata.
    """
    
    def step(self, state):
        raise NotImplementedError

    def init_state(self, batch_size=1):
        raise NotImplementedError

    def draw(self, state, return_first=True):
        raise NotImplementedError

