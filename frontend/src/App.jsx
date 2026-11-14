import { useState, useEffect, useRef } from "react";
import ImageUpload from "./components/ImageUpload";
import ConfidenceBars from "./components/ConfidenceBars";
import AssessmentCard from "./components/AssessmentCard";
import HowItWorks from "./components/HowItWorks";
import About from "./components/About";
import { predictImage, croppedImage, fetchHealth } from "./api";
import "./App.css";

const EXAMPLES = [
  { label: "Natural rock", tone: "stable", path: "/examples/stable_cliff_001.jpg" },
  { label: "Engineered", tone: "stable", path: "/examples/stable_engineered_001.jpg" },
  { label: "Crack", tone: "unstable", path: "/examples/unstable_crack_001.jpg" },
  { label: "Scarp", tone: "unstable", path: "/examples/unstable_scarp_007.jpg" },
];

// Fallbacks only. The server reports its real upload cap and thresholds on
// /health, and those win as soon as it answers. A hardcoded copy of the cap went
// stale once already: it stayed at 12MB after the backend moved to 25MB.
const DEFAULT_LIMITS = {
  max_upload_bytes: 25 * 1024 * 1024,
  thresholds: { flag: 0.35, high_confidence: 0.65 },
};

const pct = (x) => Math.round(x * 100);

const BAND_LABELS = {
  stable: "Stable",
  borderline: "Borderline",
  unstable: "Potentially unstable",
};

// Same three bands as AssessmentCard, from the thresholds the API returned with
// the result rather than a local copy.
function bandOf(result) {
  const p = result?.scores?.unstable;
  if (p == null) return null;
  if (p >= (result.unstable_high_confidence ?? 0.65)) return "unstable";
  if (p >= (result.unstable_threshold ?? 0.35)) return "borderline";
  return "stable";
}

function batchStatus(item) {
  if (item.status === "pending") return { tone: "muted", text: "Waiting" };
  if (item.status === "working") return { tone: "muted", text: "Working…" };
  if (item.status === "refused") return { tone: "muted", text: "Not assessable" };
  if (item.status === "error") return { tone: "unstable", text: "Failed" };
  const band = bandOf(item.result);
  return { tone: band, text: `${BAND_LABELS[band]} · ${pct(item.result.scores.unstable)}%` };
}

const csvCell = (v) => `"${String(v ?? "").replaceAll('"', '""')}"`;

const VIEWS = [
  ["analyze", "Analyze"],
  ["how", "How it works"],
  ["about", "About"],
];

function Spinner() {
  return <span className="spinner" aria-hidden="true" />;
}

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [croppedUrl, setCroppedUrl] = useState(null);
  const [loading, setLoading] = useState(null); // null | "analyze" | "cropped" | "example"
  const [error, setError] = useState(null);
  const [warm, setWarm] = useState(null); // null unknown | false warming | true ready
  const [view, setView] = useState("analyze");
  const [limits, setLimits] = useState(DEFAULT_LIMITS);
  // Several photos at once: [{ id, file, url, status, result, message }], where
  // status is pending | working | done | refused | error. Empty in the ordinary
  // one-photo flow, which is unchanged.
  const [batch, setBatch] = useState([]);
  const [activeId, setActiveId] = useState(null);
  // The batch loop outlives the render it started in, so it reads the selected
  // row through a ref to know whether a finished photo is the one on screen.
  const activeIdRef = useRef(activeId);
  activeIdRef.current = activeId;
  // The paste listener is bound once and keeps the first render's
  // handleFileSelected, so the cap is read through a ref rather than from state.
  const limitsRef = useRef(limits);
  limitsRef.current = limits;
  // Respect the reader's OS setting on a first visit; a stored choice always wins
  // after that. Defaulting everyone to dark ignored light-mode users entirely.
  const [theme, setTheme] = useState(() => {
    const saved = localStorage.getItem("theme");
    if (saved === "light" || saved === "dark") return saved;
    return window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark";
  });

  useEffect(() => {
    localStorage.setItem("theme", theme);
  }, [theme]);

  // The backend loads CLIP and SegFormer in a background thread at startup. Until
  // that finishes the first analysis blocks for tens of seconds, which is
  // indistinguishable from a hang. Poll until ready so the UI can say which it is.
  useEffect(() => {
    let cancelled = false;
    let timer;

    async function check() {
      try {
        const h = await fetchHealth();
        if (cancelled) return;
        setWarm(!!h.models_ready);
        if (h.max_upload_bytes && h.thresholds) {
          setLimits({ max_upload_bytes: h.max_upload_bytes, thresholds: h.thresholds });
        }
        if (!h.models_ready) timer = setTimeout(check, 2000);
      } catch {
        if (!cancelled) {
          setWarm(false);
          timer = setTimeout(check, 5000);
        }
      }
    }
    check();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, []);

  // Paste a screenshot straight in, rather than making the user save it to disk
  // first. Bound to the document so it works without focusing the dropzone.
  useEffect(() => {
    function handlePaste(e) {
      const item = [...(e.clipboardData?.items ?? [])].find((i) =>
        i.type.startsWith("image/")
      );
      if (!item) return;
      const pasted = item.getAsFile();
      if (pasted) {
        setView("analyze");
        handleFileSelected(pasted);
      }
    }
    document.addEventListener("paste", handlePaste);
    return () => document.removeEventListener("paste", handlePaste);
  }, []);

  // Every object URL created below is revoked before being replaced and on
  // unmount. Without this each new photo and crop leaks its blob for
  // the lifetime of the tab.
  function releaseDerived() {
    setCroppedUrl((url) => {
      if (url) URL.revokeObjectURL(url);
      return null;
    });
  }

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      if (croppedUrl) URL.revokeObjectURL(croppedUrl);
    };
  }, [previewUrl, croppedUrl]);

  // Validate before uploading. The backend rejects these too, but doing it here
  // turns a round trip and a status code into an instant, specific message.
  function validate(candidate) {
    if (!candidate.type.startsWith("image/")) {
      return "That file isn't an image. Choose a JPEG or PNG photo.";
    }
    const cap = limitsRef.current.max_upload_bytes;
    if (candidate.size > cap) {
      const mb = (candidate.size / 1024 / 1024).toFixed(1);
      return `That image is ${mb} MB. The limit is ${Math.round(cap / 1024 / 1024)} MB — try a smaller version.`;
    }
    return null;
  }

  function replaceBatch(next) {
    setBatch((old) => {
      old.forEach((item) => URL.revokeObjectURL(item.url));
      return next;
    });
    setActiveId(next[0]?.id ?? null);
  }

  function show(selectedFile, shownResult = null, shownError = null) {
    setPreviewUrl((old) => {
      if (old) URL.revokeObjectURL(old);
      return URL.createObjectURL(selectedFile);
    });
    setFile(selectedFile);
    setResult(shownResult);
    releaseDerived();
    setError(shownError);
  }

  function handleFileSelected(selectedFile) {
    const problem = validate(selectedFile);
    if (problem) {
      setError(problem);
      return;
    }
    replaceBatch([]);
    show(selectedFile);
  }

  function handleFilesSelected(files) {
    if (files.length === 1) {
      handleFileSelected(files[0]);
      return;
    }
    const items = files.map((f, i) => {
      const problem = validate(f);
      return {
        id: `${Date.now()}-${i}`,
        file: f,
        url: URL.createObjectURL(f),
        status: problem ? "error" : "pending",
        result: null,
        message: problem,
      };
    });
    replaceBatch(items);
    showItem(items[0]);
  }

  function showItem(item) {
    setActiveId(item.id);
    show(item.file, item.result, item.status === "done" ? null : item.message);
  }

  function handleClear() {
    setPreviewUrl((old) => {
      if (old) URL.revokeObjectURL(old);
      return null;
    });
    replaceBatch([]);
    setFile(null);
    setResult(null);
    releaseDerived();
    setError(null);
  }

  async function handleExampleClick(path) {
    // Fetching the example is a network call and can fail. Unhandled, it rejected
    // silently and the click appeared to do nothing at all.
    setLoading("example");
    setError(null);
    try {
      const res = await fetch(path);
      if (!res.ok) throw new Error(`Couldn't load that example (${res.status}).`);
      const blob = await res.blob();
      handleFileSelected(
        new File([blob], path.split("/").pop(), { type: blob.type || "image/jpeg" })
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(null);
    }
  }

  async function handleShowCropped() {
    if (!file) return;
    setLoading("cropped");
    setError(null);
    try {
      const url = await croppedImage(file);
      setCroppedUrl((old) => {
        if (old) URL.revokeObjectURL(old);
        return url;
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(null);
    }
  }

  // One photo at a time, in order. The backend holds a single model and rate
  // limits per client, so firing them all at once would only queue behind each
  // other and risk a 429 halfway through.
  async function analyzeBatch() {
    setLoading("analyze");
    setError(null);
    const update = (id, patch) => {
      setBatch((items) => items.map((it) => (it.id === id ? { ...it, ...patch } : it)));
      if (activeIdRef.current === id && patch.status !== "working") {
        setResult(patch.result ?? null);
        setError(patch.message ?? null);
      }
    };
    try {
      for (const item of batch) {
        if (item.status !== "pending") continue;
        update(item.id, { status: "working" });
        try {
          update(item.id, { status: "done", result: await predictImage(item.file) });
        } catch (err) {
          if (err.status === 429) {
            // Leave it pending so Analyze picks up from here once the limit lifts.
            update(item.id, { status: "pending" });
            setError(err.message);
            break;
          }
          update(item.id, {
            status: err.status === 422 ? "refused" : "error",
            message: err.message,
          });
        }
      }
    } finally {
      setLoading(null);
    }
  }

  // The field-test record: one row per photo, including the ones the input gate
  // refused, since the refusal rate is one of the numbers being measured.
  function downloadBatchCsv() {
    const rows = [["file", "status", "p_unstable", "band", "sky_cropped", "detail"]];
    for (const item of batch) {
      const r = item.result;
      rows.push([
        item.file.name,
        item.status,
        r ? r.scores.unstable.toFixed(4) : "",
        r ? bandOf(r) : "",
        r ? r.sky_cropped : "",
        item.message ?? "",
      ]);
    }
    const blob = new Blob([rows.map((row) => row.map(csvCell).join(",")).join("\r\n")], {
      type: "text/csv",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "groundtruth-results.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleAnalyze() {
    if (!file) return;
    if (batch.length > 0) {
      await analyzeBatch();
      return;
    }
    setLoading("analyze");
    setError(null);
    try {
      setResult(await predictImage(file));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(null);
    }
  }


  const { flag, high_confidence: high } = limits.thresholds;
  const pending = batch.filter((item) => item.status === "pending").length;
  const finished = batch.filter((item) => item.status !== "pending" && item.status !== "working");

  return (
    <div className="app" data-theme={theme}>
      <header>
        <div className="top-bar">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none">
                <path d="M2 19h20L15 6l-4 7-3-4-6 10z" fill="currentColor" opacity="0.9" />
              </svg>
            </span>
            <div>
              <h1>GroundTruth</h1>
              <p className="subtitle">Slope Surface Indicator Classifier</p>
            </div>
          </div>
          <button
            className="theme-toggle"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          >
            {theme === "dark" ? "☀ Light mode" : "☾ Dark mode"}
          </button>
        </div>

        <nav className="tabs" aria-label="Sections">
          {VIEWS.map(([id, label]) => (
            <button
              key={id}
              className={`tab${view === id ? " tab--active" : ""}`}
              aria-current={view === id ? "page" : undefined}
              onClick={() => setView(id)}
            >
              {label}
            </button>
          ))}
        </nav>
      </header>

      {view === "analyze" && (
        <>
          <p className="looks-for">
            Looks for signs such as cracks · scarps · debris · disturbed soil · undercutting · rockfall
          </p>
          <blockquote>
            Identifies visible surface indicators of potential instability. It does{" "}
            <strong>not</strong> predict landslides or assess subsurface conditions. Research
            prototype, not a safety determination — consult a qualified geotechnical professional.
          </blockquote>

          {warm === false && (
            <p className="warming" role="status">
              <span className="spinner" aria-hidden="true" />
              Loading the vision models — the first analysis will be slow until this finishes.
            </p>
          )}

          <main className="main-grid">
            <section className="upload-section">
              <ImageUpload onFilesSelected={handleFilesSelected} previewUrl={previewUrl} />

              <div className="button-row">
                <button
                  onClick={handleAnalyze}
                  disabled={!file || loading || (batch.length > 0 && pending === 0)}
                  className="btn-primary"
                >
                  {loading === "analyze" && <Spinner />}
                  {loading === "analyze"
                    ? "Working…"
                    : batch.length > 0
                      ? pending > 0
                        ? `Analyze all (${pending})`
                        : "All done"
                      : "Analyze"}
                </button>
                <button
                  onClick={handleShowCropped}
                  disabled={!file || loading}
                  className="btn-secondary"
                  title="See the image after sky and water are removed"
                >
                  {loading === "cropped" && <Spinner />}
                  {loading === "cropped" ? "Working…" : "What the model sees"}
                </button>
                {file && (
                  <button onClick={handleClear} disabled={loading} className="btn-ghost">
                    Clear
                  </button>
                )}
              </div>

              {batch.length > 0 && (
                <div className="batch">
                  <div className="batch-head">
                    <span>
                      {finished.length} of {batch.length} done
                    </span>
                    <button
                      className="batch-export"
                      onClick={downloadBatchCsv}
                      disabled={finished.length === 0}
                    >
                      Download CSV
                    </button>
                  </div>
                  <ul className="batch-list">
                    {batch.map((item) => {
                      const status = batchStatus(item);
                      return (
                        <li key={item.id}>
                          <button
                            className={`batch-row${item.id === activeId ? " batch-row--active" : ""}`}
                            aria-current={item.id === activeId ? "true" : undefined}
                            onClick={() => showItem(item)}
                          >
                            <img src={item.url} alt="" />
                            <span className="batch-name">{item.file.name}</span>
                            <span className={`batch-status batch-status--${status.tone}`}>
                              {status.text}
                            </span>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              )}

              <div className="examples">
                <span className="examples-label">Try an example</span>
                <div className="examples-grid">
                  {EXAMPLES.map((ex) => (
                    <button
                      key={ex.path}
                      className="example-card"
                      onClick={() => handleExampleClick(ex.path)}
                      disabled={!!loading}
                      title={ex.label}
                    >
                      <img src={ex.path} alt={ex.label} />
                      <span className={`example-tag example-tag--${ex.tone}`}>{ex.label}</span>
                    </button>
                  ))}
                </div>
              </div>
            </section>

            <section className="results-section" aria-live="polite" aria-busy={!!loading}>
              {error && <p className="error">{error}</p>}
              {!result && !croppedUrl && !error && (
                <div className="placeholder">
                  <svg width="34" height="34" viewBox="0 0 24 24" fill="none"
                       stroke="currentColor" strokeWidth="1.4" aria-hidden="true">
                    <path d="M3 17l5-6 4 4 3-3 6 5" strokeLinecap="round" strokeLinejoin="round" />
                    <circle cx="8.5" cy="7.5" r="1.6" />
                  </svg>
                  <p>Results will appear here.</p>
                  <span>Choose a photo, then press Analyze.</span>
                </div>
              )}
              {result && (
                <>
                  <ConfidenceBars
                    scores={result.scores}
                    threshold={result.unstable_threshold}
                  />
                  <AssessmentCard
                    assessment={result.assessment}
                    pUnstable={result.scores?.unstable}
                    threshold={result.unstable_threshold}
                    highConfidence={result.unstable_high_confidence}
                  />
                  {result.sky_cropped > 0 && (
                    <p className="crop-note">
                      Sky and open water cropped before analysis — model saw{" "}
                      {Math.round((1 - result.sky_cropped) * 100)}% of the photo.
                    </p>
                  )}
                </>
              )}
              {croppedUrl && (
                <div className="crop-panel">
                  <h3>What the model sees</h3>
                  <img src={croppedUrl} alt="The photo after sky and water removal"
                       className="crop-image" />
                  <p className="crop-hint">
                    Sky and open water are removed before analysis so the classifier reads the
                    ground, not the weather. If this crop lost the slope itself, treat the result
                    with suspicion.
                  </p>
                </div>
              )}
            </section>
          </main>

          <footer>
            <p>
              The Assessment is the actual call: it flags at {pct(flag)}% P(unstable), not 50%,
              because missing an unstable slope costs more than a false alarm. It can disagree with
              the highest confidence bar — that's intentional.
            </p>
            <ul>
              <li>P(unstable) ≥ {pct(high)}% → Potentially Unstable</li>
              <li>
                {pct(flag)}% ≤ P(unstable) &lt; {pct(high)}% → Potentially Unstable (borderline) —
                inspect further
              </li>
              <li>P(unstable) &lt; {pct(flag)}% → Stable</li>
            </ul>
          </footer>
        </>
      )}

      {view === "how" && <HowItWorks flag={flag} />}
      {view === "about" && <About />}
    </div>
  );
}
