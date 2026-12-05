
import { useState } from "react";
import {
  BrainCircuit, Activity, Cpu, Bot, Zap, Radio,
  ArrowLeft, ArrowRight, Pause, Send, CheckCircle2,
  AlertCircle, Clock, Terminal, RefreshCw
} from "lucide-react";
import "./App.css";

const WEBHOOK_URL = "http://localhost:5678/webhook/neurobot-decision";
const PREDICTION_API_URL = "http://localhost:8000/predict";

function App() {
  const [prediction, setPrediction] = useState("NOT RUN");
  const [confidence, setConfidence] = useState(0);
  const [decision, setDecision] = useState("WAIT");
  const [command, setCommand] = useState("WAIT");
  const [connected, setConnected] = useState(false);
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);
  const [message, setMessage] = useState("Select a movement to begin.");
  const [robotPosition, setRobotPosition] = useState(0);

  const movements = [
    { name: "LEFT", icon: ArrowLeft },
    { name: "RIGHT", icon: ArrowRight },
    { name: "REST", icon: Pause }
  ];

  async function runPredictionAndSend() {
    setLoading(true);
    setDecision("PENDING");
    setCommand("PENDING");
    setMessage("Running the trained CNNTransformer model...");

    try {
      // STEP 1: Get actual prediction from Python model server.
      const predictionResponse = await fetch(PREDICTION_API_URL, {
        method: "GET",
        headers: { Accept: "application/json" }
      });

      if (!predictionResponse.ok) {
        throw new Error(
          `Python prediction server returned ${predictionResponse.status}`
        );
      }

      const modelResult = await predictionResponse.json();

      const modelPrediction = String(
        modelResult.prediction || ""
      ).toUpperCase();

      const modelConfidence = Number(modelResult.confidence);

      if (!["LEFT", "RIGHT", "REST"].includes(modelPrediction)) {
        throw new Error("Python endpoint returned an invalid prediction.");
      }

      if (!Number.isFinite(modelConfidence)) {
        throw new Error("Python endpoint returned an invalid confidence score.");
      }

      setPrediction(modelPrediction);
      setConfidence(modelConfidence);

      setMessage(
        `Model predicted ${modelPrediction}. Sending result to n8n...`
      );

      // STEP 2: Send actual model output to existing n8n workflow.
      const payload = {
        prediction: modelPrediction,
        confidence: modelConfidence,
        previous_prediction: modelPrediction,
        previous_confidence: modelConfidence,
        probabilities: modelResult.probabilities || {},
        sample_index: modelResult.sample_index ?? null,
        source: modelResult.source || "CNNTransformer",
        timestamp: new Date().toISOString()
      };

      const response = await fetch(WEBHOOK_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify(payload)
      });

      if (!response.ok) {
        throw new Error(`n8n webhook returned ${response.status}`);
      }

      const responseText = await response.text();

      let result = {};

      try {
        result = responseText ? JSON.parse(responseText) : {};
      } catch {
        result = { response: responseText };
      }

      // Handle n8n responses wrapped inside a text field.
      if (typeof result.text === "string") {
        try {
          result = JSON.parse(result.text);
        } catch {
          // Retain original response if text is not JSON.
        }
      }

      const newDecision = String(
        result.decision || "UNKNOWN"
      ).toUpperCase();

      const newCommand = String(
        result.command || "UNKNOWN"
      ).toUpperCase();

      setDecision(newDecision);
      setCommand(newCommand);
      setConnected(true);

      setMessage(
        "Actual CNNTransformer prediction received and processed by n8n."
      );

      // STEP 3: Update virtual robot.
      if (newDecision === "ACT") {
        if (newCommand.includes("LEFT")) {
          setRobotPosition(-1);
        } else if (newCommand.includes("RIGHT")) {
          setRobotPosition(1);
        } else {
          setRobotPosition(0);
        }
      } else {
        setRobotPosition(0);
      }

      // STEP 4: Store activity history.
      setHistory(prev => [
        {
          prediction: modelPrediction,
          confidence: modelConfidence,
          decision: newDecision,
          command: newCommand,
          time: new Date().toLocaleTimeString()
        },
        ...prev
      ].slice(0, 6));

    } catch (error) {
      setConnected(false);
      setDecision("ERROR");
      setCommand("NO ACTION");
      setRobotPosition(0);

      setMessage(
        `${error.message}. Ensure prediction_server.py and n8n are running, and check CORS if the browser blocks the request.`
      );

    } finally {
      setLoading(false);
    }
  }

  function resetSystem() {
    setPrediction("NOT RUN");
    setConfidence(0);
    setDecision("WAIT");
    setCommand("WAIT");
    setRobotPosition(0);
    setMessage("System reset. Ready for a new prediction.");
  }

  return (
    <div className="app-shell">

      {/* SIDEBAR */}
      <aside className="sidebar">

        <div className="brand">
          <div className="brand-icon">
            <BrainCircuit size={27} />
          </div>

          <div>
            <h2>NeuroBot</h2>
            <span>INTELLIGENT BCI SYSTEM</span>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <div className="nav-item active">
          <Activity size={18} /> Dashboard
        </div>

        <div className="nav-item">
          <BrainCircuit size={18} /> EEG Recognition
        </div>

        <div className="nav-item">
          <Bot size={18} /> Robot Simulator
        </div>

        <div className="sidebar-bottom">

          <div className="system-card">
            <div className="online-dot"></div>

            <div>
              <strong>System Ready</strong>
              <p>NeuroBot Prototype</p>
            </div>
          </div>

          <span className="version">
            NEUROBOT v1.0.0
          </span>

        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">

        {/* HEADER */}
        <header className="topbar">

          <div>
            <span className="breadcrumb">
              Workspace / Dashboard
            </span>

            <h1>Brain-Controlled Robot Dashboard</h1>
          </div>

          <div className="top-status">
            <span
              className={
                connected
                  ? "status-dot green"
                  : "status-dot"
              }
            ></span>

            {connected
              ? "Agent Connected"
              : "Agent Not Connected"}
          </div>

        </header>

        {/* WELCOME */}
        <section className="welcome">

          <div>
            <span className="eyebrow">
              BRAIN COMPUTER INTERFACE
            </span>

            <h2>
              Welcome to <span>NeuroBot.</span>
            </h2>

            <p>
              Translate EEG movement intentions into
              intelligent robotic decisions.
            </p>
          </div>

          <div className="welcome-icon">
            <BrainCircuit size={72} />
          </div>

        </section>

        {/* STATISTICS */}
        <section className="stats-grid">

          <div className="stat-card">
            <div className="stat-icon purple">
              <BrainCircuit />
            </div>

            <span>AI MODEL</span>
            <h3>CNNTransformer</h3>
            <small>PyTorch · 3 classes</small>
          </div>

          <div className="stat-card">
            <div className="stat-icon cyan">
              <Activity />
            </div>

            <span>EEG INPUT</span>
            <h3>64 Channels</h3>
            <small>160 Hz · 2-second window</small>
          </div>

          <div className="stat-card">
            <div className="stat-icon green">
              <Cpu />
            </div>

            <span>PROCESSING</span>
            <h3>AI Recognition</h3>
            <small>LEFT · RIGHT · REST</small>
          </div>

          <div className="stat-card">
            <div className="stat-icon orange">
              <Zap />
            </div>

            <span>AGENTIC LAYER</span>
            <h3>n8n Workflow</h3>
            <small>ACT / WAIT decisions</small>
          </div>

        </section>

        {/* MOVEMENT RECOGNITION HEADING */}
        <div className="section-heading">

          <div>
            <span className="eyebrow">
              LIVE DEMONSTRATION
            </span>

            <h2>Movement Recognition</h2>
          </div>

          <button
            className="reset-btn"
            onClick={resetSystem}
          >
            <RefreshCw size={15} />
            Reset
          </button>

        </div>

        <section className="work-grid">

          {/* EEG PREDICTION PANEL */}
          <div className="panel prediction-panel">

            <div className="panel-heading">

              <div>
                <h3>
                  <BrainCircuit size={19} />
                  EEG Movement Prediction
                </h3>

                <p>
                  Run inference using the trained
                  CNNTransformer model.
                </p>
              </div>

              <span className="live-badge">
                MODEL MODE
              </span>

            </div>

            {/* MOVEMENT DISPLAY */}
            <div className="movement-options">

              {movements.map(({ name, icon: Icon }) => (

                <button
                  key={name}
                  className={`movement-btn ${
                    prediction === name ? "selected" : ""
                  }`}
                  type="button"
                  disabled
                >
                  <Icon size={23} />
                  <span>{name}</span>
                </button>

              ))}

            </div>

            {/* PREDICTION RESULT */}
            <div className="prediction-result">

              <span className="result-label">
                CURRENT PREDICTION
              </span>

              <h2>{prediction}</h2>

              <div className="confidence-header">
                <span>Confidence Score</span>

                <strong>
                  {(confidence * 100).toFixed(1)}%
                </strong>
              </div>

              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{
                    width: `${confidence * 100}%`
                  }}
                ></div>
              </div>

            </div>

            {/* RUN MODEL BUTTON */}
            <button
              className="primary-btn"
              onClick={runPredictionAndSend}
              disabled={loading}
            >

              {loading
                ? <RefreshCw className="spin" size={18} />
                : <Send size={18} />
              }

              {loading
                ? "Running Model..."
                : "Run EEG Prediction & Send to AI Agent"
              }

            </button>

          </div>

          {/* AI AGENT PANEL */}
          <div className="panel agent-panel">

            <div className="panel-heading">

              <div>
                <h3>
                  <Bot size={19} />
                  Agentic AI Decision
                </h3>

                <p>n8n movement decision layer</p>
              </div>

              <span className="agent-symbol">
                <Zap size={20} />
              </span>

            </div>

            <div className="decision-box">

              <span className="result-label">
                AI DECISION
              </span>

              <h2
                className={
                  decision === "ACT" ? "act-text" : ""
                }
              >
                {decision}
              </h2>

              <p>
                {decision === "ACT"
                  ? "Movement approved"
                  : "Awaiting agent decision"
                }
              </p>

            </div>

            <div className="command-row">
              <span>ROBOT COMMAND</span>
              <strong>{command}</strong>
            </div>

            <div className="connection-row">

              <span>Webhook Status</span>

              <strong
                className={
                  connected
                    ? "success-text"
                    : "muted-text"
                }
              >
                {connected ? "Connected" : "Not connected"}
              </strong>

            </div>

            <div className="agent-message">

              {connected
                ? <CheckCircle2 size={17} />
                : <AlertCircle size={17} />
              }

              <span>{message}</span>

            </div>

          </div>

        </section>

        {/* ROBOT SIMULATOR HEADING */}
        <div className="section-heading robot-heading">

          <div>
            <span className="eyebrow">
              VIRTUAL ENVIRONMENT
            </span>

            <h2>Robot Simulator</h2>
          </div>

          <span className="sim-badge">
            <Radio size={14} />
            SIMULATION
          </span>

        </div>

        {/* ROBOT SIMULATOR */}
        <section className="panel robot-panel">

          <div className="robot-info">
            <h3>NeuroBot Virtual Robot</h3>

            <p>
              Visual representation of the agent's
              movement decision.
            </p>
          </div>

          <div className="robot-track">

            <div className="direction-label left-label">
              LEFT
            </div>

            <div className="direction-label right-label">
              RIGHT
            </div>

            <div className="robot-floor"></div>

            <div
              className="robot-character"
              style={{
                left: `calc(50% + ${robotPosition * 28}%)`
              }}
            >

              <div className="robot-head">
                <div className="robot-eyes">
                  <i></i>
                  <i></i>
                </div>
              </div>

              <div className="robot-body">
                <div className="robot-core"></div>
              </div>

              <div className="robot-legs">
                <i></i>
                <i></i>
              </div>

            </div>

          </div>

          <div className="robot-footer">
            <span>Current State</span>

            <strong>
              {decision === "ACT"
                ? command
                : "STATIONARY"
              }
            </strong>
          </div>

        </section>

        {/* ACTIVITY HISTORY */}
        <div className="section-heading history-heading">

          <div>
            <span className="eyebrow">
              SYSTEM LOGS
            </span>

            <h2>Recent Activity</h2>
          </div>

        </div>

        <section className="panel history-panel">

          {history.length === 0 ? (

            <div className="empty-history">
              <Clock size={24} />

              <p>
                No activity yet. Run your first prediction.
              </p>
            </div>

          ) : (

            history.map((item, index) => (

              <div className="history-row" key={index}>

                <div className="history-icon">
                  <Terminal size={17} />
                </div>

                <div className="history-details">

                  <strong>
                    {item.prediction} → {item.decision}
                  </strong>

                  <small>
                    {item.time} ·{" "}
                    {(item.confidence * 100).toFixed(1)}%
                    confidence
                  </small>

                </div>

                <span className="history-command">
                  {item.command}
                </span>

              </div>

            ))

          )}

        </section>

        {/* FOOTER */}
        <footer>
          <span>
            NEUROBOT · EEG + CNNTRANSFORMER + AGENTIC AI
          </span>

          <span>Prototype Demonstration</span>
        </footer>

      </main>
    </div>
  );
}

export default App;
