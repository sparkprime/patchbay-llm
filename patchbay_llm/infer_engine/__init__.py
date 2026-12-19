"""The inference API.

Speaks the hub vocabulary (:mod:`patchbay_llm.events`) where its meaning is
identical -- ``Media``, ``Thought``, ``ToolCall``, ``ToolResult``, ``Usage``,
``Stop`` -- and adds its own types only where the guarantees differ:
``Breakpoint`` (a prompt-assembly marker with no journal meaning),
``Request``/``Knobs`` (call parameters), and the wire-level ``Delta`` family
(provider stream increments, consumed only inside this package).
"""
