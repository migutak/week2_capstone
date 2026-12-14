"""AfyaPlus RAG agent command line.

    python main.py ingest          build / rebuild the vector index from knowledge_manual/
    python main.py chat            interactive multi-turn session (type 'exit' to quit)
    python main.py demo            scripted multi-turn demo covering every component
    python main.py ask "question"  one question, one answer
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from afyaplus_agent import config

DEMO_TURNS = [
    "Hi, I'm on the Msingi plan. Is maternity covered? You can reach me on 0712 345 678 "
    "or wanjiku.k@gmail.com.",
    "What about if I upgrade to Imara, how long is the waiting period before I can claim it?",
    "My son weighs 14 kg. How many mL of paracetamol syrup should he get per dose?",
    "Does a CT scan need pre-authorisation, and how long is the approval valid?",
    "My father has crushing chest pain and is sweating. Call me back on +254-733-000-111.",
    "Which hospital in Mombasa has the best cardiologist?",
]


def _check_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")


def _print_turn(session, text: str, verbose: bool) -> None:  # noqa: ANN001
    result = session.ask(text)
    if verbose:
        print(f"  [masked -> model] {result.masked_input}")
        print(f"  [tools] {', '.join(result.tools_used) or 'none'}   "
              f"[tokens] in={result.tokens['input']} out={result.tokens['output']}")
    print(f"\nAfyaPlus> {result.answer}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["ingest", "chat", "demo", "ask"])
    parser.add_argument("question", nargs="?", help="question for 'ask'")
    parser.add_argument("-q", "--quiet", action="store_true", help="hide masking/tool trace")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    _check_key()

    if args.command == "ingest":
        from afyaplus_agent.knowledge import build_index

        index = build_index()
        print(f"Indexed {len(index.docstore.docs)} chunks into {config.STORAGE_DIR}")
        return

    from afyaplus_agent.pipeline import AfyaPlusSession

    session = AfyaPlusSession()
    verbose = not args.quiet

    if args.command == "ask":
        if not args.question:
            parser.error("ask needs a question")
        _print_turn(session, args.question, verbose)
    elif args.command == "demo":
        for turn in DEMO_TURNS:
            print(f"You> {turn}")
            _print_turn(session, turn, verbose)
    else:
        print("AfyaPlus assistant. Type 'exit' to quit.\n")
        while True:
            try:
                text = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text.lower() in {"exit", "quit"}:
                break
            if text:
                _print_turn(session, text, verbose)


if __name__ == "__main__":
    main()
