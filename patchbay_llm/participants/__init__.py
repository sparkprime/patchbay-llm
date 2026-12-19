"""Participants: things that stream events when shown state.

``act(state) -> AsyncIterator[Event | LiveUpdate]`` is the whole protocol
(satisfied structurally -- there is no base class to import). A participant
is constructor-injected with everything it needs; it is handed state at call
time and nothing else, and it knows nothing about the theatre that calls it.
"""
