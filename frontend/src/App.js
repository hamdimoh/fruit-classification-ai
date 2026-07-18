import React, { useState } from 'react';
import axios from 'axios';
import './App.css';

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [selectedModelName, setSelectedModelName] = useState("");
  const [showInfo, setShowInfo] = useState(false);

  const handleFileChange = (e) => {
    const selected = e.target.files[0];
    if (!selected) return;
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResults(null);
  };

  const handleUpload = async () => {
    if (!file) return;
    setLoading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await axios.post('http://127.0.0.1:5000/predict', formData);
      setResults(res.data);
      
      // Automatisch das erste verfügbare Modell auswählen
      const availableModels = Object.keys(res.data.resnet_models);
      if (availableModels.length > 0) {
        setSelectedModelName(availableModels[0]);
      }
    } catch (err) {
      alert("Fehler: Backend nicht erreichbar.");
    }
    setLoading(false);
  };

  const handleReset = () => {
    setResults(null);
    setFile(null);
    setPreview(null);
    setSelectedModelName("");
  };

  return (
    <div className="dashboard">
      
      <div className="header-row">
        <h1>🍎 Fruit AI Analyst</h1>
        <button className="info-btn" onClick={() => setShowInfo(true)}>
          ℹ️ Info
        </button>
      </div>

      {showInfo && (
        <div className="modal-overlay" onClick={() => setShowInfo(false)}>
          <div className="modal-content" onClick={e => e.stopPropagation()}>
            <div className="modal-header">
              <h2>System Architektur</h2>
              <button className="close-btn" onClick={() => setShowInfo(false)}>×</button>
            </div>
            <div className="modal-body">
              <h3>Verfügbare Modelle</h3>
              <ul>
                <li><strong>OpenAI CLIP:</strong> Zero-Shot Learning (Multimodal)</li>
                <li><strong>Logistic Regression:</strong> Linearer Klassifikator</li>
                <li><strong>SVM (RBF):</strong> Support Vector Machine</li>
                <li><strong>Random Forest:</strong> Entscheidungsbäume</li>
                <li><strong>KNN:</strong> K-Nearest Neighbors</li>
                <li><strong>LightGBM:</strong> Gradient Boosting</li>
                <li><strong>MLP:</strong> Neuronales Netz</li>
              </ul>
            </div>
          </div>
        </div>
      )}

      {!results && (
        <div className="upload-section">
           <label htmlFor="file-upload" className="upload-container">
              {preview ? (
                <img src={preview} alt="Vorschau" className="preview-img-small" />
              ) : (
                <div className="upload-placeholder">
                  <span style={{fontSize: '4rem'}}>☁️</span>
                  <p>Bild auswählen</p>
                </div>
              )}
              <input id="file-upload" type="file" style={{display:'none'}} onChange={handleFileChange} accept="image/*" />
           </label>
           
           <button className="btn" onClick={handleUpload} disabled={!file || loading}>
             {loading ? "⏳ ..." : "🚀 Analyse Starten"}
           </button>
        </div>
      )}

      {results && (
        <div className="content-grid">
          
          <div className="image-section">
            <div className="img-card-wrapper">
                <img src={preview} alt="Original" style={{width: '100%', borderRadius: '15px'}} />
            </div>
            <button className="btn btn-secondary" onClick={handleReset}>
              🔙 Zurück
            </button>
          </div>

          <div className="results-section">
            
            {/* CLIP */}
            <div className="model-box">
              <div className="model-header-row">
                <strong>OpenAI CLIP</strong>
                <span className="badge badge-ai">Zero-Shot</span>
              </div>
              <Bars data={results.clip_result} color="#10b981" />
            </div>

            {/* DYNAMISCHE LISTE DER ANDEREN MODELLE */}
            <div className="model-box">
              <div className="model-header-row">
                <select 
                  className="model-select"
                  value={selectedModelName}
                  onChange={(e) => setSelectedModelName(e.target.value)}
                >
                  {results.resnet_models && Object.keys(results.resnet_models).map(name => (
                    <option key={name} value={name}>{name}</option>
                  ))}
                </select>
                <span className="badge">ResNet Features</span>
              </div>
              
              {selectedModelName && results.resnet_models[selectedModelName] ? (
                <Bars data={results.resnet_models[selectedModelName]} color="#3b82f6" />
              ) : (
                <div style={{padding:20}}>Keine Daten.</div>
              )}
            </div>

          </div>
        </div>
      )}
    </div>
  );
}

function Bars({ data, color }) {
  if (!data || data.length === 0) return <div style={{padding:10}}>Keine Daten.</div>;

  const topResult = data[0];
  const isUncertain = topResult.value < 70.0;

  return (
    <div className="bars-wrapper">
      {isUncertain && (
        <div className="warning-box">
          ⚠️ Unsichere Vorhersage ({topResult.value.toFixed(1)}%)
        </div>
      )}
      {data.slice(0, 5).map((item, index) => {
        let barColor = (index === 0 && !isUncertain) ? color : '#334155';
        if (index === 0 && isUncertain) barColor = '#94a3b8';

        return (
          <div key={index} className="bar-row">
            <span className="label-text">{item.name}</span>
            <div className="bar-container">
              <div className="bar-fill" style={{ width: `${item.value}%`, backgroundColor: barColor }}></div>
            </div>
            <span className="percent-text">{item.value.toFixed(1)}%</span>
          </div>
        );
      })}
    </div>
  );
}

export default App;