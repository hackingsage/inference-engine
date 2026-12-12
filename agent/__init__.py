"""A minimal tool-using agent, built on nothing but the standard library.

Modules:
    llm    - talks to any OpenAI-compatible /v1/chat/completions endpoint (our Go gateway)
    tools  - the actions the agent may take, each with a safety boundary
    loop   - the agent loop: think -> act -> observe -> repeat
"""
