"""python -m copilot serve | ask "question" | inspect TEST TEMPLATE"""
import json
import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("serve", "ask", "inspect"):
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "serve":
        import uvicorn
        uvicorn.run("copilot.api:app", host="127.0.0.1", port=8765)
    elif cmd == "ask":
        from copilot.assistant import Assistant
        from copilot.llm import LLMClient
        from copilot.store import Store
        r = Assistant(LLMClient(), Store()).ask(" ".join(sys.argv[2:]))
        print(r.answer, "\nSources:", ", ".join(r.citations))
    else:
        import cv2

        from copilot.detect import Detector
        det = Detector.load("models/detector.joblib")
        t, r = cv2.imread(sys.argv[2], 0), cv2.imread(sys.argv[3], 0)
        print(json.dumps([d.as_dict() for d in det.predict(t, r, min_score=0.5)], indent=2))


if __name__ == "__main__":
    main()
