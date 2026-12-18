import { useEffect, useRef, useState, type FormEvent } from "react";
import { Answer, citations, isRefusal } from "./answer";
import { AskError, ask, wake, type QueryResult } from "./api";

const EXAMPLES = [
  "What does the media matching feature do?",
  "How do I create control rules for an inserter?",
  "What is the capital of France?",
];

const REPO = "https://github.com/abhirammv2000/Ricoh";

interface Turn {
  id: number;
  question: string;
  started: number;
  result?: QueryResult;
  error?: string;
}

function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, []);
  const seconds = Math.floor((now - since) / 1000);
  return (
    <p className="muted">
      Searching the documents and writing an answer… {seconds}s
      {seconds >= 15 && " (the first question after a quiet spell also waits for the server to start)"}
    </p>
  );
}

function Result({ result }: { result: QueryResult }) {
  if (result.degraded) {
    return (
      <div className="degraded" role="status">
        <p>{result.answer}</p>
        <ul>
          {result.sources?.map((s, i) => (
            <li key={i}>
              <span className="cite">{s.document}, p. {s.page}</span> {s.excerpt}
            </li>
          ))}
        </ul>
      </div>
    );
  }
  const cited = citations(result.answer);
  return (
    <>
      {isRefusal(result.answer) ? (
        <p className="refusal">Not in the documents this demo searches, so it declined instead of guessing.</p>
      ) : (
        <Answer text={result.answer} />
      )}
      {cited.length > 0 && (
        <p className="small muted">
          Sources: {cited.map((c) => `${c.document} p. ${c.page}`).join(" · ")}
        </p>
      )}
      <p className="meta">
        {result.latency_seconds.toFixed(1)} s · ${result.cost_usd.toFixed(4)} · {result.llm_calls} model call
        {result.llm_calls === 1 ? "" : "s"}
      </p>
    </>
  );
}

export default function App() {
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const nextId = useRef(1);
  const busy = turns.some((t) => !t.result && !t.error);

  useEffect(() => wake(), []);

  async function submit(text: string) {
    const query = text.trim();
    if (!query || busy) return;
    const id = nextId.current++;
    setTurns((all) => [{ id, question: query, started: Date.now() }, ...all]);
    setQuestion("");
    try {
      const result = await ask(query);
      setTurns((all) => all.map((t) => (t.id === id ? { ...t, result } : t)));
    } catch (e) {
      const error = e instanceof AskError ? e.message : "Something went wrong. Try again.";
      setTurns((all) => all.map((t) => (t.id === id ? { ...t, error } : t)));
    }
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    submit(question);
  }

  return (
    <main className="page">
      <header>
        <h1>Citera</h1>
        <p className="lead">
          Ask about RICOH ProcessDirector. Answers come only from its documentation and cite the page they came from.
        </p>
        <p className="small muted">
          This demo searches 46 of the 733 documents and runs on Gemini Flash behind a FastAPI service on Google Cloud
          Run. Questions outside those documents are refused rather than guessed.
        </p>
      </header>

      <form onSubmit={onSubmit} className="ask">
        <textarea
          aria-label="Your question"
          value={question}
          maxLength={2000}
          rows={2}
          placeholder="Ask a question about RICOH ProcessDirector"
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit(question);
            }
          }}
        />
        <button type="submit" disabled={busy || !question.trim()}>Ask</button>
      </form>
      <div className="examples">
        {EXAMPLES.map((example) => (
          <button key={example} className="chip" disabled={busy} onClick={() => submit(example)}>
            {example}
          </button>
        ))}
      </div>

      {turns.map((turn) => (
        <article key={turn.id} className="turn">
          <h2>{turn.question}</h2>
          {turn.result && <Result result={turn.result} />}
          {turn.error && <p className="error" role="alert">{turn.error}</p>}
          {!turn.result && !turn.error && <Elapsed since={turn.started} />}
        </article>
      ))}

      <footer className="small muted">
        Measured on the full corpus: 0.96 groundedness and 0.97 correctness on 100 questions, with an LLM judge checked
        against human labels. <a href={REPO}>Code and evaluation on GitHub</a>.
      </footer>
    </main>
  );
}
