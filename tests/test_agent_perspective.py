from llm_talk.agent import AutonomousAgent
from llm_talk.config import AgentConfig


def test_system_override_neutralizes_prompt_with_empty_string():
    agent = AutonomousAgent(
        AgentConfig(id="agent_a", name="Ornith", model="ornith:9b", override_system=True)
    )
    wire = agent.build_wire_messages(kickoff_trigger="")
    assert wire == [
        {"role": "system", "content": ""},
        {"role": "user", "content": ""},
    ]


def test_perspective_role_symmetry_and_no_hidden_text():
    a = AutonomousAgent(AgentConfig(id="a", name="A", model="ornith:9b"))
    b = AutonomousAgent(AgentConfig(id="b", name="B", model="gemma4:e4b"))

    # A speaks first
    a.record_self_turn("Hello from A")
    b.receive_utterance("Hello from A")

    wire_b = b.build_wire_messages()
    assert wire_b == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "Hello from A"},
    ]

    # B replies
    b.record_self_turn("Hi A, this is B")
    a.receive_utterance("Hi A, this is B")

    wire_a = a.build_wire_messages()
    assert wire_a == [
        {"role": "system", "content": ""},
        {"role": "assistant", "content": "Hello from A"},
        {"role": "user", "content": "Hi A, this is B"},
    ]


def test_fifo_context_trimming_respects_budget():
    agent = AutonomousAgent(
        AgentConfig(id="a", name="A", model="ornith:9b", num_ctx=1024)
    )
    for i in range(40):
        agent.receive_utterance(f"user message {i} " + ("word " * 40))
        agent.record_self_turn(f"assistant reply {i} " + ("reply " * 40))

    wire = agent.build_wire_messages()
    # System message stays first, oldest turns dropped cleanly
    assert wire[0] == {"role": "system", "content": ""}
    assert len(wire) < 40
    assert "user message 0" not in str(wire)
    assert "assistant reply 39" in str(wire)


def test_output_language_german_and_english():
    de_agent = AutonomousAgent(
        AgentConfig(id="a", name="Ornith", model="ornith:9b"),
        output_language="de",
    )
    en_agent = AutonomousAgent(
        AgentConfig(id="b", name="Gemma", model="gemma4:e4b"),
        output_language="en",
    )

    assert de_agent.build_wire_messages(kickoff_trigger="") == [
        {"role": "system", "content": "Antworte ausschließlich auf Deutsch."},
        {"role": "user", "content": ""},
    ]
    assert en_agent.build_wire_messages(kickoff_trigger="") == [
        {"role": "system", "content": "Respond only in English."},
        {"role": "user", "content": ""},
    ]


def test_peer_awareness_ai_peer_and_named_peer():
    cfg_a = AgentConfig(id="a", name="Ornith 9B", model="ornith:9b")
    cfg_b = AgentConfig(id="b", name="Gemma 4 E4B", model="gemma4:e4b")

    ai_agent = AutonomousAgent(cfg_a, peer_awareness="ai_peer", peers=[cfg_b])
    assert ai_agent.build_wire_messages(kickoff_trigger="") == [
        {
            "role": "system",
            "content": "You are conversing with another AI language model, not a human.",
        },
        {"role": "user", "content": ""},
    ]

    named_en = AutonomousAgent(
        cfg_a,
        output_language="en",
        peer_awareness="named_peer",
        peers=[cfg_b],
    )
    assert named_en.build_wire_messages(kickoff_trigger="") == [
        {
            "role": "system",
            "content": (
                "You are Ornith 9B (ornith:9b), conversing with another AI language model: "
                "Gemma 4 E4B (gemma4:e4b), not a human. Respond only in English."
            ),
        },
        {"role": "user", "content": ""},
    ]

    named_de = AutonomousAgent(
        cfg_b,
        output_language="de",
        peer_awareness="named_peer",
        peers=[cfg_a],
    )
    assert named_de.build_wire_messages(kickoff_trigger="") == [
        {
            "role": "system",
            "content": (
                "Du bist Gemma 4 E4B (gemma4:e4b) und unterhältst dich mit einem anderen "
                "KI-Sprachmodell: Ornith 9B (ornith:9b), nicht mit einem Menschen. "
                "Antworte ausschließlich auf Deutsch."
            ),
        },
        {"role": "user", "content": ""},
    ]


