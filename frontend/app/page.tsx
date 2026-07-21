"use client";

import React, { useState, useEffect, useCallback } from "react";
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, AreaChart, Area, PieChart, Pie, Cell, Legend,
} from "recharts";

// ── Types ──────────────────────────────────────────────────────────
type TelemetryPacket = {
  timestamp: string;
  spacecraft_id: string;
  mission_phase: string;
  parameters: Record<string, { value: number; unit: string; status: string }>;
};

type DashboardData = {
  packets_processed: number;
  buffer_size: number;
  active_spacecraft: number;
  total_spacecraft: number;
  current_phase: string;
  current_spacecraft: string;
  anomalies: { total: number; statistical: number; ml: number; failure_mode: number };
  health: { score: number; status: string };
};

type TelemetryParam = {
  parameter: string;
  value: number;
  unit: string;
  subsystem: string;
  status: string;
  nominal_value: number;
  description: string;
};

type Alert = {
  id: string;
  title: string;
  severity: string;
  status: string;
  created_at: string;
  parameter?: string;
};

const STATUS_COLORS: Record<string, string> = {
  NOMINAL: "#22c55e",
  WARNING: "#eab308",
  CRITICAL: "#ef4444",
};

const SEVERITY_COLORS: Record<string, string> = {
  INFO: "#3b82f6",
  LOW: "#22c55e",
  MEDIUM: "#eab308",
  HIGH: "#f97316",
  CRITICAL: "#ef4444",
};

// ── Helpers ────────────────────────────────────────────────────────
const fetcher = async (url: string) => {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
};

const formatTime = (iso: string) => {
  if (!iso) return "";
  try {
    return new Date(iso).toLocaleTimeString();
  } catch {
    return iso;
  }
};

// ── Subsystem color mapping ────────────────────────────────────────
const SUBSYSTEM_COLORS: Record<string, string> = {
  POWER: "#f59e0b",
  THERMAL: "#ef4444",
  COMM: "#3b82f6",
  ADCS: "#8b5cf6",
  PROP: "#06b6d4",
  DH: "#10b981",
  PAYLOAD: "#ec4899",
  STRUCT: "#78716c",
  GNC: "#84cc16",
};

// ── Components ─────────────────────────────────────────────────────
function HealthGauge({ score, status }: { score: number; status: string }) {
  const color = score >= 0.9 ? "#22c55e" : score >= 0.7 ? "#eab308" : "#ef4444";
  const angle = score * 180;

  return (
    <div className="flex flex-col items-center">
      <svg width="120" height="80" viewBox="0 0 120 60">
        <path d="M 10 50 A 50 50 0 0 1 110 50" fill="none" stroke="#1e293b" strokeWidth="8" strokeLinecap="round" />
        <path d="M 10 50 A 50 50 0 0 1 110 50" fill="none" stroke={color} strokeWidth="8" strokeLinecap="round"
          strokeDasharray={`${angle * 0.555} 200`} />
        <text x="60" y="50" textAnchor="middle" fill={color} fontSize="14" fontWeight="bold">
          {(score * 100).toFixed(1)}%
        </text>
      </svg>
      <span className="text-xs font-medium" style={{ color }}>{status}</span>
    </div>
  );
}

function AnomalyPie({ data }: { data: { name: string; value: number }[] }) {
  const COLORS = ["#3b82f6", "#8b5cf6", "#ec4899"];
  return (
    <ResponsiveContainer width="100%" height={180}>
      <PieChart>
        <Pie data={data} cx="50%" cy="50%" innerRadius={35} outerRadius={55}
          dataKey="value" label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}>
          {data.map((_, i) => (<Cell key={i} fill={COLORS[i % COLORS.length]} />))}
        </Pie>
        <Tooltip />
      </PieChart>
    </ResponsiveContainer>
  );
}

function TelemetryChart({ data, param }: { data: { time: string; value: number }[]; param: string }) {
  if (!data.length) return <div className="text-gray-500 text-sm p-4">No data available</div>;

  return (
    <ResponsiveContainer width="100%" height={200}>
      <AreaChart data={data}>
        <defs>
          <linearGradient id={`grad-${param}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.3} />
            <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
        <XAxis dataKey="time" tick={{ fill: "#94a3b8", fontSize: 10 }} />
        <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
        <Tooltip contentStyle={{ backgroundColor: "#1e293b", border: "1px solid #475569", borderRadius: "8px" }} />
        <Area type="monotone" dataKey="value" stroke="#3b82f6" fill={`url(#grad-${param})`} strokeWidth={2} />
      </AreaChart>
    </ResponsiveContainer>
  );
}

function AlertBadge({ severity }: { severity: string }) {
  const colors: Record<string, string> = {
    CRITICAL: "bg-red-900/50 text-red-300 border-red-700",
    HIGH: "bg-orange-900/50 text-orange-300 border-orange-700",
    MEDIUM: "bg-yellow-900/50 text-yellow-300 border-yellow-700",
    LOW: "bg-green-900/50 text-green-300 border-green-700",
    INFO: "bg-blue-900/50 text-blue-300 border-blue-700",
  };
  return (
    <span className={`px-2 py-0.5 rounded text-xs font-medium border ${colors[severity] || colors.INFO}`}>
      {severity}
    </span>
  );
}

function SubsystemCard({ name, score, status, params }: { name: string; score: number; status: string; params: number }) {
  const color = score >= 0.9 ? "#22c55e" : score >= 0.7 ? "#eab308" : "#ef4444";
  return (
    <div className="bg-slate-800/50 rounded-lg p-3 border border-slate-700/50">
      <div className="flex items-center justify-between mb-2">
        <span className="text-sm font-medium text-slate-300">{name}</span>
        <span className="text-xs px-2 py-0.5 rounded" style={{ backgroundColor: `${color}20`, color }}>
          {(score * 100).toFixed(0)}%
        </span>
      </div>
      <div className="w-full bg-slate-700 rounded-full h-1.5">
        <div className="h-1.5 rounded-full transition-all duration-500" style={{ width: `${score * 100}%`, backgroundColor: color }} />
      </div>
      <div className="text-xs text-slate-500 mt-1">{params} parameters</div>
    </div>
  );
}

// ── Main Dashboard ─────────────────────────────────────────────────
export default function Dashboard() {
  const [packet, setPacket] = useState<TelemetryPacket | null>(null);
  const [dashboard, setDashboard] = useState<DashboardData | null>(null);
  const [parameters, setParameters] = useState<TelemetryParam[]>([]);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [paramsHistory, setParamsHistory] = useState<Record<string, { time: string; value: number }[]>>({});
  const [config, setConfig] = useState<any>(null);
  const [selectedParam, setSelectedParam] = useState<string>("BATTERY_SOC");
  const [wsConnected, setWsConnected] = useState(false);
  const [loading, setLoading] = useState(true);

  // ── Fetch data ───────────────────────────────────────────────────
  const fetchAll = useCallback(async () => {
    try {
      const [dash, pkt, paramsData, alertData, cfg] = await Promise.all([
        fetcher("/api/dashboard"),
        fetcher("/api/telemetry/latest"),
        fetcher("/api/telemetry/parameters"),
        fetcher("/api/alerts/"),
        fetcher("/api/config"),
      ]);
      setDashboard(dash);
      setPacket(pkt.packet);
      setParameters(paramsData.parameters || []);
      setAlerts(alertData.alerts || []);
      setConfig(cfg);
      setLoading(false);
    } catch (e) {
      console.error("Fetch error:", e);
    }
  }, []);

  // ── Initial load ─────────────────────────────────────────────────
  useEffect(() => {
    fetchAll();

    // WebSocket
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/telemetry`;
    let ws: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout>;

    const connectWs = () => {
      try {
        ws = new WebSocket(wsUrl);
        ws.onopen = () => setWsConnected(true);
        ws.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data);
            setPacket(data);
          } catch { /* ignore parse errors */ }
        };
        ws.onclose = () => {
          setWsConnected(false);
          reconnectTimer = setTimeout(connectWs, 3000);
        };
        ws.onerror = () => ws?.close();
      } catch {
        reconnectTimer = setTimeout(connectWs, 5000);
      }
    };

    connectWs();
    const pollTimer = setInterval(fetchAll, 5000);

    return () => {
      clearInterval(pollTimer);
      clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, [fetchAll]);

  // ── Track parameter history for chart ────────────────────────────
  useEffect(() => {
    if (!packet) return;
    const time = formatTime(packet.timestamp);

    setParamsHistory((prev) => {
      const next = { ...prev };
      for (const [key, val] of Object.entries(packet.parameters)) {
        const entry = { time, value: val.value };
        next[key] = [...(next[key] || []).slice(-30), entry];
      }
      return next;
    });
  }, [packet]);

  // ── Count by status ──────────────────────────────────────────────
  const statusCounts = { NOMINAL: 0, WARNING: 0, CRITICAL: 0 };
  for (const p of parameters) {
    if (statusCounts[p.status as keyof typeof statusCounts] !== undefined) {
      statusCounts[p.status as keyof typeof statusCounts]++;
    }
  }

  // ── Active alerts by severity ────────────────────────────────────
  const activeAlerts = alerts.filter((a) => a.status === "OPEN" || a.status === "ACKNOWLEDGED");

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-900">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-500 mx-auto mb-4" />
          <p className="text-slate-400">Loading Astra AI Dashboard...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-900 text-white p-4 md:p-6">
      {/* ── Header ─────────────────────────────────────────────── */}
      <header className="flex items-center justify-between mb-6 pb-4 border-b border-slate-700/50">
        <div>
          <h1 className="text-2xl font-bold bg-gradient-to-r from-blue-400 to-purple-400 bg-clip-text text-transparent">
            🛰️ Astra AI
          </h1>
          <p className="text-xs text-slate-500 mt-1">Spacecraft Telemetry Intelligence Platform</p>
        </div>
        <div className="flex items-center gap-4">
          {packet && (
            <div className="text-right text-xs text-slate-400">
              <div>{packet.spacecraft_id}</div>
              <div className="text-slate-500">Phase: {packet.mission_phase}</div>
            </div>
          )}
          <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-xs ${
            wsConnected ? "bg-green-900/50 text-green-300" : "bg-red-900/50 text-red-300"
          }`}>
            <span className={`h-2 w-2 rounded-full ${wsConnected ? "bg-green-400 animate-pulse" : "bg-red-400"}`} />
            {wsConnected ? "Live" : "Polling"}
          </div>
        </div>
      </header>

      {/* ── Top Row: Health + Stats ─────────────────────────────── */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-6">
        {/* Health Score */}
        <div className="bg-slate-800/50 rounded-xl p-4 border border-slate-700/50 flex items-center justify-center">
          {dashboard && <HealthGauge score={dashboard.health.score} status={dashboard.health.status} />}
        </div>

        {/* Stats Cards */}
        {[
          { label: "Packets", value: dashboard?.packets_processed || 0, icon: "📊", color: "text-blue-400" },
          { label: "Buffer", value: dashboard?.buffer_size || 0, icon: "💾", color: "text-emerald-400" },
          { label: "Spacecraft", value: `${dashboard?.active_spacecraft || 0}/${dashboard?.total_spacecraft || 0}`, icon: "🛰️", color: "text-violet-400" },
        ].map((stat) => (
          <div key={stat.label} className="bg-slate-800/50 rounded-xl p-4 border border-slate-700/50">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs text-slate-500">{stat.label}</span>
              <span className={stat.color}>{stat.icon}</span>
            </div>
            <div className="text-2xl font-bold">{stat.value.toLocaleString()}</div>
          </div>
        ))}
      </div>

      {/* ── Main Grid ───────────────────────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-6">
        {/* ── Left Column: Telemetry Chart ─────────────────────── */}
        <div className="lg:col-span-2 space-y-6">
          {/* Parameter Chart */}
          <div className="bg-slate-800/50 rounded-xl p-4 border border-slate-700/50">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-sm font-semibold text-slate-300">Parameter Trend: {selectedParam}</h2>
              <select
                value={selectedParam}
                onChange={(e) => setSelectedParam(e.target.value)}
                className="bg-slate-700 text-white text-xs rounded-lg px-3 py-1.5 border border-slate-600"
              >
                {parameters.slice(0, 20).map((p) => (
                  <option key={p.parameter} value={p.parameter}>{p.parameter}</option>
                ))}
              </select>
            </div>
            <TelemetryChart data={paramsHistory[selectedParam] || []} param={selectedParam} />
          </div>

          {/* Parameters Table */}
          <div className="bg-slate-800/50 rounded-xl p-4 border border-slate-700/50">
            <h2 className="text-sm font-semibold text-slate-300 mb-3">Parameters ({parameters.length})</h2>
            <div className="overflow-y-auto max-h-64">
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-slate-500 border-b border-slate-700">
                    <th className="text-left py-2 pr-2">Parameter</th>
                    <th className="text-right pr-2">Value</th>
                    <th className="text-left px-2">Unit</th>
                    <th className="text-left px-2">Status</th>
                    <th className="text-left pl-2">Subsystem</th>
                  </tr>
                </thead>
                <tbody>
                  {parameters.map((p) => (
                    <tr key={p.parameter} className="border-b border-slate-800 hover:bg-slate-700/30 cursor-pointer"
                      onClick={() => setSelectedParam(p.parameter)}>
                      <td className="py-1.5 pr-2 font-medium text-slate-300">{p.parameter}</td>
                      <td className="text-right pr-2 font-mono">{typeof p.value === "number" ? p.value.toFixed(2) : p.value}</td>
                      <td className="px-2 text-slate-500">{p.unit}</td>
                      <td className="px-2"><span style={{ color: STATUS_COLORS[p.status] }}>●</span> {p.status}</td>
                      <td className="pl-2 text-slate-500">{p.subsystem}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* ── Right Column: Alerts + Anomalies ─────────────────── */}
        <div className="space-y-6">
          {/* Anomaly Breakdown */}
          <div className="bg-slate-800/50 rounded-xl p-4 border border-slate-700/50">
            <h2 className="text-sm font-semibold text-slate-300 mb-3">Anomaly Breakdown</h2>
            {dashboard && (
              <AnomalyPie data={[
                { name: "Statistical", value: dashboard.anomalies.statistical || 1 },
                { name: "ML", value: dashboard.anomalies.ml || 1 },
                { name: "Failure", value: dashboard.anomalies.failure_mode || 1 },
              ]} />
            )}
            <div className="text-center text-xs text-slate-500 mt-1">
              Total: {dashboard?.anomalies.total || 0}
            </div>
          </div>

          {/* Subsystem Health */}
          <div className="bg-slate-800/50 rounded-xl p-4 border border-slate-700/50">
            <h2 className="text-sm font-semibold text-slate-300 mb-3">Subsystem Health</h2>
            <div className="grid grid-cols-1 gap-2">
              {Object.entries(SUBSYSTEM_COLORS).map(([name]) => {
                const subParams = parameters.filter((p) => p.subsystem === name);
                const avgHealth = subParams.length > 0
                  ? subParams.filter((p) => p.status === "NOMINAL").length / subParams.length
                  : 1;
                const overallStatus = avgHealth >= 0.9 ? "NOMINAL" : avgHealth >= 0.7 ? "WARNING" : "CRITICAL";
                return (
                  <SubsystemCard key={name} name={name} score={avgHealth} status={overallStatus} params={subParams.length} />
                );
              })}
            </div>
          </div>

          {/* Active Alerts */}
          <div className="bg-slate-800/50 rounded-xl p-4 border border-slate-700/50">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-sm font-semibold text-slate-300">Active Alerts</h2>
              {activeAlerts.length > 0 && (
                <span className="bg-red-900/50 text-red-300 text-xs px-2 py-0.5 rounded-full">{activeAlerts.length}</span>
              )}
            </div>
            {activeAlerts.length === 0 ? (
              <p className="text-xs text-slate-500">No active alerts</p>
            ) : (
              <div className="space-y-2 max-h-48 overflow-y-auto">
                {activeAlerts.slice(0, 10).map((alert) => (
                  <div key={alert.id} className="bg-slate-700/30 rounded-lg p-2.5 text-xs">
                    <div className="flex items-center justify-between mb-1">
                      <span className="font-medium text-slate-300 truncate max-w-[180px]">{alert.title}</span>
                      <AlertBadge severity={alert.severity} />
                    </div>
                    <div className="flex justify-between text-slate-500">
                      <span>{alert.parameter || "—"}</span>
                      <span>{formatTime(alert.created_at)}</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* ── Bottom Row: Status Summary ─────────────────────────── */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Status Distribution */}
        <div className="bg-slate-800/50 rounded-xl p-4 border border-slate-700/50">
          <h2 className="text-sm font-semibold text-slate-300 mb-3">Status Distribution</h2>
          <div className="flex gap-2 text-xs">
            {[
              { label: "Nominal", count: statusCounts.NOMINAL, color: "bg-green-500" },
              { label: "Warning", count: statusCounts.WARNING, color: "bg-yellow-500" },
              { label: "Critical", count: statusCounts.CRITICAL, color: "bg-red-500" },
            ].map((s) => (
              <div key={s.label} className="flex-1 bg-slate-700/30 rounded-lg p-3 text-center">
                <div className={`h-2 w-2 rounded-full ${s.color} mx-auto mb-1`} />
                <div className="text-lg font-bold">{s.count}</div>
                <div className="text-slate-500">{s.label}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Alert Severity */}
        <div className="bg-slate-800/50 rounded-xl p-4 border border-slate-700/50">
          <h2 className="text-sm font-semibold text-slate-300 mb-3">Alert Severity</h2>
          <div className="flex gap-2 text-xs">
            {Object.entries(SEVERITY_COLORS).map(([sev, color]) => {
              const count = alerts.filter((a) => a.severity === sev).length;
              return (
                <div key={sev} className="flex-1 bg-slate-700/30 rounded-lg p-3 text-center">
                  <div className="text-lg font-bold" style={{ color }}>{count}</div>
                  <div className="text-slate-500">{sev}</div>
                </div>
              );
            })}
          </div>
        </div>

        {/* System Info */}
        <div className="bg-slate-800/50 rounded-xl p-4 border border-slate-700/50">
          <h2 className="text-sm font-semibold text-slate-300 mb-3">System Info</h2>
          {config && (
            <div className="space-y-1 text-xs text-slate-400">
              <div className="flex justify-between"><span>Version</span><span className="text-slate-300">{config.app_version}</span></div>
              <div className="flex justify-between"><span>Environment</span><span className="text-slate-300">{config.env}</span></div>
              <div className="flex justify-between"><span>LLM</span><span className={config.enable_llm ? "text-green-400" : "text-red-400"}>{config.enable_llm ? "Enabled" : "Disabled"}</span></div>
              <div className="flex justify-between"><span>Forecasting</span><span className={config.enable_forecasting ? "text-green-400" : "text-red-400"}>{config.enable_forecasting ? "Enabled" : "Disabled"}</span></div>
              <div className="flex justify-between"><span>ML Detection</span><span className={config.enable_ml_detector ? "text-green-400" : "text-red-400"}>{config.enable_ml_detector ? "Enabled" : "Disabled"}</span></div>
              <div className="flex justify-between"><span>Stream Hz</span><span className="text-slate-300">{config.telemetry_stream_hz}</span></div>
              <div className="flex justify-between"><span>Forecast Horizon</span><span className="text-slate-300">{config.forecast_horizon}</span></div>
            </div>
          )}
        </div>
      </div>

      {/* ── Footer ──────────────────────────────────────────────── */}
      <footer className="mt-8 pt-4 border-t border-slate-800 text-center text-xs text-slate-600">
        Astra AI v{config?.app_version || "1.0.0"} — ISRO Spacecraft Telemetry Intelligence Platform
      </footer>
    </div>
  );
}
