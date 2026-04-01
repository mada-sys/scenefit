import { useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [file, setFile] = useState(null);
  const [occasion, setOccasion] = useState("office");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [preview, setPreview] = useState(null);

  const occasions = [
    "office",
    "interview",
    "university",
    "first_date",
    "party",
    "dinner",
  ];

  const handleFileChange = (e) => {
    const selected = e.target.files[0];
    setFile(selected);

    if (selected) {
      setPreview(URL.createObjectURL(selected));
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();

    if (!file) {
      alert("Alege o imagine mai întâi.");
      return;
    }

    const formData = new FormData();
    formData.append("occasion", occasion);
    formData.append("file", file);

    try {
      setLoading(true);
      setResult(null);

      const response = await axios.post("http://127.0.0.1:8000/upload", formData, {
        headers: {
          "Content-Type": "multipart/form-data",
        },
      });

      setResult(response.data);
    } catch (error) {
      console.error(error);
      alert("A apărut o eroare la analiză.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <div className="container">
        <h1>SceneFit</h1>
        <p className="subtitle">Contextual Virtual Stylist</p>

        <form className="card form-card" onSubmit={handleSubmit}>
          <label>Ocazie</label>
          <select value={occasion} onChange={(e) => setOccasion(e.target.value)}>
            {occasions.map((occ) => (
              <option key={occ} value={occ}>
                {occ}
              </option>
            ))}
          </select>

          <label>Încarcă imagine</label>
          <input type="file" accept="image/*" onChange={handleFileChange} />

          {preview && (
            <div className="preview-box">
              <img src={preview} alt="preview" className="preview-image" />
            </div>
          )}

          <button type="submit" disabled={loading}>
            {loading ? "Analizez..." : "Analyze outfit"}
          </button>
        </form>

        {result && (
          <div className="results">
            <div className="card">
              <h2>Rezultat general</h2>
              <p><strong>Ocazie:</strong> {result.occasion}</p>
              <p><strong>Scor ocazie:</strong> {result.occasion_score}/10</p>
              <p><strong>Feedback:</strong> {result.occasion_feedback}</p>
              <p><strong>Eleganță:</strong> {result.elegance_level} ({result.elegance_score}/10)</p>
              <p><strong>Expunere:</strong> {result.exposure_level}</p>
              <p><strong>Tip estimat:</strong> {result.estimated_garment_type}</p>
            </div>

            <div className="card">
              <h2>Vibe</h2>
              <p><strong>Primary vibe:</strong> {result.style_vibe?.primary_vibe}</p>
              <p><strong>Secondary vibe:</strong> {result.style_vibe?.secondary_vibe}</p>
              <p><strong>Vibe match:</strong> {result.vibe_match?.vibe_match_feedback}</p>
            </div>

            <div className="card">
              <h2>Top prezis din baza de date</h2>
              {result.predicted_top_item ? (
                <>
                  <p><strong>Subcategorie:</strong> {result.predicted_top_item.subcategory}</p>
                  <p><strong>Elegance score:</strong> {result.predicted_top_item.elegance_score}</p>
                  <p><strong>Coverage:</strong> {result.predicted_top_item.coverage_level}</p>
                  <p>
                    <strong>Ocazii recomandate:</strong>{" "}
                    {result.predicted_top_item.recommended_occasions?.join(", ")}
                  </p>
                </>
              ) : (
                <p>Nu s-a prezis o piesă superioară.</p>
              )}
            </div>

            <div className="card">
              <h2>Motive</h2>
              <ul>
                {result.occasion_reasons?.map((reason, index) => (
                  <li key={index}>{reason}</li>
                ))}
              </ul>
            </div>

            <div className="card">
              <h2>Culori detectate</h2>
              <div className="colors">
                {result.colors?.map((color, index) => (
                  <div key={index} className="color-wrapper">
                    <div
                      className="color-box"
                      style={{ backgroundColor: `rgb(${color[0]}, ${color[1]}, ${color[2]})` }}
                    />
                    <span>{`rgb(${color[0]}, ${color[1]}, ${color[2]})`}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="card">
              <h2>Imagine segmentată</h2>
              {result.annotated_image_url && (
                <img
                  src={`http://127.0.0.1:8000${result.annotated_image_url}`}
                  alt="annotated"
                  className="annotated-image"
                />
              )}
            </div>

            <div className="card">
              <h2>Cele mai potrivite ocazii</h2>
              <ul>
                {result.best_occasions?.map((item, index) => (
                  <li key={index}>
                    {item[0]} — {item[1]}/10
                  </li>
                ))}
              </ul>
            </div>

            <div className="card">
              <h2>Cele mai slabe ocazii</h2>
              <ul>
                {result.worst_occasions?.map((item, index) => (
                  <li key={index}>
                    {item[0]} — {item[1]}/10
                  </li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;