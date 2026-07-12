"use client";

import React from "react";

interface TelemetryData {
  timestamp: string;
  spacecraft_id: string;
  mission_phase: string;
  parameters: Record<string, {
    value: number;
    unit: string;
    status: "NOMINAL" | "WARNING" | "CRITICAL";
  }>;
}

interface MetricCardProps {
  title: string;
  value: string | number;
  unit?: string;
  status?: "nominal" | "warning" | "critical";
}

function MetricCard({ title, value, unit, status = "nominal" }: MetricCardProps) {
  const statusColors = {
    nominal: "border-green-700 bg-green-900/20",
    warning: "border-yellow-700 bg-yellow-900/20",
    critical: "border-red-700 bg-red-900/20",
  };

  const statusText = {
    nominal: "text-green-400",
    warning: "text-yellow-400",
    critical: "text-red-400",
  };

  return (
    <div className={`rounded-lg border ${statusColors[status]} p-4`}>
      <div className="text-sm text-gray-400 mb-1">{title}</div>
      <div className={`text-3xl font-bold ${statusText[status]}`}>
        {value}
        {unit && <span className="text-lg ml-1">{unit}</span>}
      </div>
    </div>
  );
}

function TelemetryTable({ telemetry }: { telemetry: TelemetryData }) {
  const params = telemetry.parameters || {};
  const importantKeys = [
    "BATTERY_SOC", "BATTERY_VOLTAGE", "SPACECRAFT_TEMP", "ELECTRONICS_TEMP",
    "SOLAR_PANEL_ANGLE", "SOLAR_ARRAY_CURRENT", "ANTENNA_SIGNAL_STRENGTH",
    "DOWNLINK_SNR", "THRUSTER_PRESSURE", "FUEL_LEVEL",
    "ATTITUDE_ROLL", "REACTION_WHEEL_SPEED_1", "CPU_USAGE", "MEMORY_USAGE",
  ];

  return (
    <div className="overflow-hidden rounded-lg border border-gray-700">
      <table className="min-w-full divide-y divide-gray-700">
        <thead className="bg-gray-800">
          <tr>
            <th className="px-4 py-2 text-left text-xs font-medium text-gray-400 uppercase">Parameter</th>
            <th className="px-4 py-2 text-right text-xs font-medium text-gray-400 uppercase">Value</th>
            <th className="px-4 py-2 text-right text-xs font-medium text-gray-400 uppercase">Status</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-gray-700 bg-gray-900/50">
          {importantKeys.map((key) => {
            const param = params[key];
            if (!param) return null;
            const statusClass = param.status === "CRITICAL" ? "text-red-400" :
                               param.status === "WARNING" ? "text-yellow-400" :
                               "text-green-400";
            return (
              <tr key={key} className="hover:bg-gray-800/50">
                <td className="px-4 py-2 text-sm text-gray-300">{key}</td>
                <td className="px-4 py-2 text-sm text-right text-white font-mono">
                  {param.value.toLocaleString(undefined, { maximumFractionDigits: 2 })}
                  <span className="text-gray-500 ml-1">{param.unit}</span>
                </td>
                <td className={`px-4 py-2 text-sm text-right font-medium ${statusClass}`}>
                  {param.status}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export default function Home() {
  const [telemetry, setTelemetry] = React.useState<TelemetryData | null>(null);
  const [llmAnalysis, setLlmAnalysis] = React.useState<any>(null);
  const [anomalyResult, setAnomalyResult] = React.useState<any>(null);
  const [connected, setConnected] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    // Use fetch to get telemetry data from API
    const fetchTelemetry = async () => {
      try {
        const res = await fetch("/api/telemetry/latest?spacecraft_id=CHANDRAYAAN-3");
        if (!res.ok) throw new Error("API not ready");
        const data = await res.json();
        if (data.parameters && Object.keys(data.parameters).length > 0) {
          setTelemetry(data as TelemetryData);
          setConnected(true);
          setError(null);
        }
      } catch (err: any) {
        setError(err.message);
        setConnected(false);
      }
    };

    // Poll every 2 seconds
    fetchTelemetry();
    const interval = setInterval(fetchTelemetry, 2000);

    return () => clearInterval(interval);
  }, []);

  // Analysis
  React.useEffect(() => {
    if (!telemetry) return;

    const analyze = async () => {
      try {
        const res = await fetch("/api/anomalies/detect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(telemetry),
        });
        if (res.ok) {
          const data = await res.json();
          setAnomalyResult(data);
        }
      } catch {}
    };

    analyze();
  }, [telemetry]);

  React.useEffect(() => {
    if (!telemetry) return;

    const getLLMAnalysis = async () => {
      try {
        const res = await fetch("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(telemetry),
        });
        if (res.ok) {
          const data = await res.json();
          setLlmAnalysis(data);
        }
      } catch {}
    };

    // Only run LLM analysis occasionally
    const timer = setTimeout(getLLMAnalysis, 3000);
    return () => clearTimeout(timer);
  }, [telemetry?.timestamp]);

  const hasAnomalies = anomalyResult?.statistical_detections?.length > 0;
  const anomalyCount = anomalyResult?.statistical_detections?.length || 0;

  return (
    <main className="min-h-screen">
      {/* Header */}
      <header className="border-b border-gray-700 bg-gray-900/50 backdrop-blur-sm">
        <div className="max-w-7xl mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-3xl font-bold">
                <span className="text-blue-400">Astra</span>{" "}
                <span className="text-gray-100">AI</span>
              </h1>
              <p className="text-sm text-gray-400 mt-1">
                Spacecraft Telemetry LLM · ISRO Mission Operations
              </p>
            </div>
            <div className="text-right">
              <div className="flex items-center gap-2">
                <span className={`w-3 h-3 rounded-full ${connected ? "bg-green-500" : "bg-red-500"}`}></span>
                <span className="text-sm text-gray-400">
                  {connected ? "Live" : "Disconnected"}
                </span>
              </div>
              {telemetry && (
                <p className="text-sm text-gray-500 mt-1">
                  {telemetry.spacecraft_id} · {telemetry.mission_phase}
                </p>
              )}
            </div>
          </div>
        </div>
      </header>

      <div className="max-w-7xl mx-auto px-4 py-6">
        {error && (
          <div className="mb-6 p-4 bg-yellow-900/30 border border-yellow-700 rounded-lg">
            <p className="text-yellow-400">Starting up... Telemetry stream initializing.</p>
            <p className="text-sm text-gray-400 mt-1">The system will begin receiving data shortly.</p>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Main Telemetry Display */}
          <div className="lg:col-span-2 space-y-6">
            {/* Key Metrics */}
            {telemetry && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                <MetricCard
                  title="Battery SOC"
                  value={(telemetry.parameters.BATTERY_SOC?.value ?? 0).toFixed(1)}
                  unit="%"
                  status={(telemetry.parameters.BATTERY_SOC?.value ?? 100) > 50 ? "nominal" : "warning"}
                />
                <MetricCard
                  title="Spacecraft Temp"
                  value={(telemetry.parameters.SPACECRAFT_TEMP?.value ?? 0).toFixed(1)}
                  unit="°C"
                  status={(telemetry.parameters.SPACECRAFT_TEMP?.value ?? 0) < 50 ? "nominal" : "warning"}
                />
                <MetricCard
                  title="Signal Strength"
                  value={(telemetry.parameters.ANTENNA_SIGNAL_STRENGTH?.value ?? 0).toFixed(0)}
                  unit="dBm"
                  status={(telemetry.parameters.ANTENNA_SIGNAL_STRENGTH?.value ?? -100) > -130 ? "nominal" : "warning"}
                />
                <MetricCard
                  title="Thruster Pressure"
                  value={(telemetry.parameters.THRUSTER_PRESSURE?.value ?? 0).toFixed(1)}
                  unit="bar"
                  status={(telemetry.parameters.THRUSTER_PRESSURE?.value ?? 40) > 25 ? "nominal" : "warning"}
                />
              </div>
            )}

            {/* Telemetry Table */}
            {telemetry && (
              <div>
                <h2 className="text-lg font-semibold text-gray-200 mb-3">
                  Telemetry Parameters
                  <span className="text-sm text-gray-500 ml-2">
                    ({Object.keys(telemetry.parameters || {}).length} total)
                  </span>
                </h2>
                <TelemetryTable telemetry={telemetry} />
              </div>
            )}

            {!telemetry && !error && (
              <div className="flex items-center justify-center h-64">
                <div className="text-center">
                  <div className="w-12 h-12 border-2 border-blue-500 border-t-transparent rounded-full animate-spin mx-auto mb-4"></div>
                  <p className="text-gray-400">Awaiting telemetry data...</p>
                </div>
              </div>
            )}
          </div>

          {/* Analysis Panel */}
          <div className="space-y-6">
            {/* Anomaly Alerts */}
            <div className={`rounded-lg border p-4 ${
              hasAnomalies ? "border-red-700 bg-red-900/20" : "border-gray-700 bg-gray-800/50"
            }`}>
              <h3 className="font-semibold mb-3 flex items-center gap-2">
                <span className={`w-2 h-2 rounded-full ${hasAnomalies ? "bg-red-500 anomaly-pulse" : "bg-green-500"}`}></span>
                Anomaly Detection
              </h3>
              {hasAnomalies ? (
                <div className="space-y-2">
                  <p className="text-red-400 text-sm font-medium">
                    {anomalyCount} anomaly(ies) detected
                  </p>
                  {anomalyResult.statistical_detections.slice(0, 5).map((d: any, i: number) => (
                    <div key={i} className="text-sm bg-red-950/50 rounded p-2">
                      <span className="text-red-300 font-medium">{d.parameter}</span>
                      <span className={`ml-2 text-xs px-1.5 py-0.5 rounded ${
                        d.severity === "CRITICAL" ? "bg-red-700 text-white" : "bg-yellow-700 text-yellow-100"
                      }`}>{d.severity}</span>
                      <p className="text-gray-400 text-xs mt-1">{d.anomaly_type}</p>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-gray-400 text-sm">All systems nominal</p>
              )}
            </div>

            {/* LLM Analysis */}
            <div className="rounded-lg border border-gray-700 bg-gray-800/50 p-4">
              <h3 className="font-semibold text-gray-200 mb-3">LLM Analysis</h3>
              {llmAnalysis ? (
                <div className="space-y-3">
                  {llmAnalysis.analysis && (
                    <>
                      <div className={`text-sm px-3 py-2 rounded ${
                        llmAnalysis.analysis.severity === "CRITICAL" ? "bg-red-950/50 text-red-300" :
                        llmAnalysis.analysis.severity === "HIGH" ? "bg-yellow-950/50 text-yellow-300" :
                        "bg-green-950/50 text-green-300"
                      }`}>
                        {llmAnalysis.health_summary || llmAnalysis.analysis.description}
                      </div>

                      {llmAnalysis.analysis.description && (
                        <p className="text-sm text-gray-300">{llmAnalysis.analysis.description}</p>
                      )}

                      {llmAnalysis.analysis.root_cause && (
                        <div>
                          <span className="text-xs text-gray-500">Root Cause:</span>
                          <p className="text-sm text-gray-300">{llmAnalysis.analysis.root_cause}</p>
                        </div>
                      )}

                      {llmAnalysis.analysis.recommended_actions && (
                        <div>
                          <span className="text-xs text-gray-500">Recommended Actions:</span>
                          <ul className="list-disc list-inside text-sm text-gray-300 mt-1">
                            {llmAnalysis.analysis.recommended_actions.slice(0, 3).map((a: string, i: number) => (
                              <li key={i}>{a}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {llmAnalysis.analysis.cascading_risks && llmAnalysis.analysis.cascading_risks.length > 0 && (
                        <div>
                          <span className="text-xs text-gray-500">Cascading Risks:</span>
                          <ul className="list-disc list-inside text-sm text-red-300 mt-1">
                            {llmAnalysis.analysis.cascading_risks.map((r: string, i: number) => (
                              <li key={i}>{r}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </>
                  )}
                </div>
              ) : (
                <p className="text-sm text-gray-400">Awaiting LLM analysis...</p>
              )}
            </div>

            {/* Status */}
            <div className="rounded-lg border border-gray-700 bg-gray-800/50 p-4">
              <h3 className="font-semibold text-gray-200 mb-2">System Status</h3>
              <div className="space-y-1 text-sm">
                <div className="flex justify-between">
                  <span className="text-gray-400">Connection</span>
                  <span className={connected ? "text-green-400" : "text-red-400"}>
                    {connected ? "Connected" : "Disconnected"}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-gray-400">Parameters</span>
                  <span className="text-gray-300">{telemetry ? Object.keys(telemetry.parameters).length : 0}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-gray-400">Anomalies</span>
                  <span className={hasAnomalies ? "text-red-400" : "text-green-400"}>
                    {anomalyCount}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Footer */}
      <footer className="border-t border-gray-800 mt-12 py-6">
        <div className="max-w-7xl mx-auto px-4 text-center text-sm text-gray-500">
          <p>Astra AI · Spacecraft Telemetry LLM · Built for ISRO Missions</p>
          <p className="mt-1">Chandrayaan · Mangalyaan · Aditya-L1</p>
        </div>
      </footer>
    </main>
  );
}
