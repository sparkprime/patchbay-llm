"""The classic theatre: a perfect-information dyad of one human and one agent.

A **classic theatre** is a theatre of exactly two participants, one of which is
a human. The journal is **totally ordered** -- append-only, no fork, no join, no
rewind.  Both participants have shared access to the complete history (the
journal), so the interaction is a *perfect-information dyad*: the information
channel is complete by construction.  Recall imperfections -- human forgetting,
LLM context compression -- are properties of the participants at the
implementation layer, not of the theatre's information structure.

This concept encompasses **chat bots** and **coding agents** (human-in-the-loop
with a single LLM).  It does **not** encompass multi-agent systems (debate /
critic theatres), fully automated processes (batch / always-on theatres with no
human), group chats (concurrent theatre), or search (branching state).

Although the structure of the theatre is the same in both cases, the theatre
is implemented once: :mod:`patchbay_llm.classic_theatre.theatre` owns the
journal and the floor. On top of it we provide two frontends for two different
user interfaces - ACP for graphical UIs and also a simple REPL for kicking the
tyres from the commandline. A frontend only supplies the human's input and
forwards the theatre's out-of-band controls (cancel, close) from wherever
they can arrive; arbitration is shared. The ACP frontend is a server
(:mod:`patchbay_llm.classic_theatre.acp_server`) that hosts one theatre per
session; the REPL is a single theatre, thin enough to be only an example,
wired up in ``examples/classic_theatre/repl_demo.py``.

"""
