import { useCallback, useRef, useState } from "react";
import "./App.css";

const API = import.meta.env.VITE_API_URL?.replace(/\/$/, "") || "/api";

export default function App() {
  const [previewUrl, setPreviewUrl] = useState(null);
  const [resultUrl, setResultUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef(null);
  const blobUrlsRef = useRef({ preview: null, result: null });

  const revokeBlobs = () => {
    if (blobUrlsRef.current.preview) URL.revokeObjectURL(blobUrlsRef.current.preview);
    if (blobUrlsRef.current.result) URL.revokeObjectURL(blobUrlsRef.current.result);
    blobUrlsRef.current = { preview: null, result: null };
  };

  const runColorize = useCallback(async (file) => {
    if (!file || !file.type.startsWith("image/")) {
      setError("Please drop an image file (PNG, JPEG, WebP, etc.).");
      return;
    }
    setError(null);
    revokeBlobs();
    const preview = URL.createObjectURL(file);
    blobUrlsRef.current.preview = preview;
    setPreviewUrl(preview);
    setResultUrl(null);
    setLoading(true);

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch(`${API}/colorize`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const text = await res.text();
        throw new Error(text || res.statusText);
      }
      const blob = await res.blob();
      const out = URL.createObjectURL(blob);
      blobUrlsRef.current.result = out;
      setResultUrl(out);
    } catch (e) {
      setError(e.message || String(e));
      revokeBlobs();
      setPreviewUrl(null);
      setResultUrl(null);
    } finally {
      setLoading(false);
    }
  }, []);

  const onDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const f = e.dataTransfer?.files?.[0];
    if (f) runColorize(f);
  };

  const onDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(true);
  };

  const onDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
  };

  return (
    <div className="layout">
      <header className="header">
        <h1 className="page-title">Image colorization</h1>
      </header>

      <div
        className={`dropzone ${dragActive ? "active" : ""} ${loading ? "loading" : ""}`}
        onDrop={onDrop}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          className="hidden-input"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) runColorize(f);
            e.target.value = "";
          }}
        />
        {loading ? (
          <span className="hint">Colorizing…</span>
        ) : (
          <>
            <span className="hint">Drop image here</span>
            <span className="hint-small">or click to browse</span>
          </>
        )}
      </div>

      {error && <div className="error">{error}</div>}

      <div className="panels">
        <div className="panel">
          <div className="panel-label">Original image</div>
          <div className="frame">
            {previewUrl ? (
              <img src={previewUrl} alt="Original preview" />
            ) : (
              <span className="placeholder">No image yet</span>
            )}
          </div>
        </div>
        <div className="panel">
          <div className="panel-label">Colorized output</div>
          <div className="frame">
            {resultUrl ? (
              <img src={resultUrl} alt="Colorized result" />
            ) : (
              <span className="placeholder">{loading ? "…" : "Colorized image appears here"}</span>
            )}
          </div>
        </div>
      </div>

      {resultUrl && (
        <p className="download-row">
          <a className="download" href={resultUrl} download="colorized.png">
            Download PNG
          </a>
        </p>
      )}
    </div>
  );
}
