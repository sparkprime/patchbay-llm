"""The root of patchbay_llm.

Vocabulary is hub-and-spoke. The top level is the hub: the common language every
submodule shares. A submodule may depend on the hub; the hub never depends on a
submodule. Submodules intenally use a combination of the top level types (whose
meaning is the same everywhere) and their own types.

The concept of "theatre" is very important. A theatre is a submodule
representing a specific application. For example, a theatre might be a chat
application, a code generation tool, or a data analysis platform. Each theatre
defines its own state shape and how it processes events, but they all share the
common vocabulary defined in the hub. Theatres are thus called because they have
participants. These concepts are imposed on us by LLM pretraining. The
participants could be humans interacting either locally or remotely, or they
could be classic algorithms, or a manifested form of I/O. They can also be
LLM-enabled algorithms. One kind of theatre might have an LLM participant by
itself. Another might have a human and an LLM participant. Another might be an
unsupervised group of LLM participants. The theatre can impose structure on the
participants, e.g deciding how they share information. It also controls the
timing, when participants contribute and when they do not.

The types defined here are the events that can occur as the theatre progresses.
They can be useful for presenting the state to humans, building prompts for
LLMs, etc. They are also partial events that are arriving via streaming, and the
capability to turn a complete set of partial event updates into a fully formed
event.

There is no _sequence_ of events defined here, such as a journal or a conversation
history. That is the responsibility of the theatre, which might use a linear
arrangement, a DAG, a custom medium or whatever it needs to orchestrate the
participants.

``participants/`` holds the things a theatre calls to get events -- an LLM, a
human, a clock -- constructor-injected with everything they need and otherwise
independent of any specific theatre.
"""
