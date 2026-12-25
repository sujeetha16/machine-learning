import React, { useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Html, Line, OrbitControls, Stars } from "@react-three/drei";
import * as THREE from "three";
import type { GraphEdge, GraphNode } from "../types/cpatv";

interface NeuralNexusSceneProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedId: string | null;
  onSelect: (rawId: string) => void;
  includeTypes: string[];
  highlightMode: string;
  highlightedIds: Set<string>;
  reducedMotion: boolean;
  force2D: boolean;
  resetSignal: number;
}

const NODE_COLORS: Record<GraphNode["kind"], string> = {
  Agent: "#60a5fa",
  Claim: "#22d3ee",
  Evidence: "#14b8a6",
  EvidenceUnknown: "#ef4444",
  Verifier: "#8b5cf6",
};

const EDGE_COLORS: Record<string, string> = {
  DIRECTLY_DERIVED_FROM: "#22d3ee",
  REPRODUCED_FROM: "#f59e0b",
  SUMMARIZED_FROM: "#8b5cf6",
  INHERITED_FROM: "#f472b6",
  INDEPENDENTLY_OBTAINED_FROM: "#14b8a6",
  UNKNOWN_DEPENDENCY: "#ef4444",
  SUPPORTS: "#3b82f6",
  CONTRADICTS: "#ef4444",
  VERIFICATION_PLANNED: "#a78bfa",
  SUBMITTED_BY: "#475569",
};

function NodeMesh({
  node,
  isSelected,
  isHighlighted,
  dimmed,
  onSelect,
  onHover,
  reducedMotion,
}: {
  node: GraphNode;
  isSelected: boolean;
  isHighlighted: boolean;
  dimmed: boolean;
  onSelect: (id: string) => void;
  onHover: (node: GraphNode | null) => void;
  reducedMotion: boolean;
}) {
  const meshRef = useRef<THREE.Mesh>(null);
  let color = NODE_COLORS[node.kind] || "#94a3b8";
  if (node.kind === "Claim") {
    if (node.status === "COMPLETED") color = "#10b981";
    else if (node.status === "FAILED") color = "#ef4444";
    else if (node.status === "INCONCLUSIVE") color = "#d97706";
    else if (node.status === "VERIFY") color = "#f59e0b";
  }
  const scale = isSelected ? 1.38 : isHighlighted ? 1.18 : 1.0;

  useFrame((_, delta) => {
    if (!reducedMotion && meshRef.current && (isSelected || node.kind === "Claim")) {
      meshRef.current.rotation.y += delta * 0.3;
    }
  });

  return (
    <group position={[node.x, node.y, node.z]}>
      <mesh
        ref={meshRef}
        scale={scale}
        onClick={(e) => {
          e.stopPropagation();
          onSelect(node.raw_id);
        }}
        onPointerOver={(e) => {
          e.stopPropagation();
          onHover(node);
        }}
        onPointerOut={() => onHover(null)}
      >
        {node.kind === "Agent" && <boxGeometry args={[0.48, 0.48, 0.48]} />}
        {node.kind === "Claim" && <octahedronGeometry args={[0.42, 0]} />}
        {node.kind === "Evidence" && <sphereGeometry args={[0.28, 20, 20]} />}
        {node.kind === "EvidenceUnknown" && <tetrahedronGeometry args={[0.36, 0]} />}
        {node.kind === "Verifier" && <coneGeometry args={[0.32, 0.56, 6]} />}
        <meshStandardMaterial
          color={isSelected ? "#facc15" : color}
          emissive={isSelected ? "#f59e0b" : isHighlighted ? "#22d3ee" : color}
          emissiveIntensity={isSelected ? 0.75 : isHighlighted ? 0.5 : 0.25}
          roughness={0.25}
          metalness={0.35}
          transparent={dimmed}
          opacity={dimmed ? 0.32 : 1.0}
        />
      </mesh>
      <Html distanceFactor={13} position={[0, 0.52, 0]} style={{ pointerEvents: "none" }}>
        <div
          style={{
            fontSize: "10px",
            fontWeight: 600,
            color: isSelected ? "#fef08a" : "#e2e8f0",
            background: "rgba(4, 7, 17, 0.78)",
            border: `1px solid ${isSelected ? "#facc15" : "rgba(56,189,248,0.28)"}`,
            padding: "1px 5px",
            borderRadius: "4px",
            whiteSpace: "nowrap",
          }}
        >
          {node.label}
        </div>
      </Html>
    </group>
  );
}

function Fallback2DCanvas({
  nodes,
  edges,
  selectedId,
  highlightedIds,
  onSelect,
}: {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedId: string | null;
  highlightedIds: Set<string>;
  onSelect: (id: string) => void;
}) {
  const nodeMap = useMemo(() => new Map(nodes.map((n) => [n.id, n])), [nodes]);
  const project = (n: GraphNode) => ({
    cx: 380 + n.x * 42,
    cy: 235 + n.y * 28,
  });

  return (
    <svg viewBox="0 0 760 470" style={{ width: "100%", height: "100%" }}>
      {edges.map((e) => {
        const src = nodeMap.get(e.source);
        const dst = nodeMap.get(e.target);
        if (!src || !dst) return null;
        const p1 = project(src);
        const p2 = project(dst);
        return (
          <line
            key={e.id}
            x1={p1.cx}
            y1={p1.cy}
            x2={p2.cx}
            y2={p2.cy}
            stroke={EDGE_COLORS[e.relation] || "#64748b"}
            strokeWidth={1.6}
            strokeDasharray={e.relation === "UNKNOWN_DEPENDENCY" ? "4 3" : undefined}
            opacity={0.75}
          />
        );
      })}
      {nodes.map((n) => {
        const { cx, cy } = project(n);
        const isSel = n.raw_id === selectedId;
        const isHl = highlightedIds.has(n.raw_id);
        return (
          <g key={n.id} style={{ cursor: "pointer" }} onClick={() => onSelect(n.raw_id)}>
            <circle
              cx={cx}
              cy={cy}
              r={isSel ? 12 : 9}
              fill={NODE_COLORS[n.kind]}
              stroke={isSel ? "#facc15" : isHl ? "#f59e0b" : "#0f172a"}
              strokeWidth={isSel ? 3 : 1.5}
            />
            <text x={cx} y={cy - 14} textAnchor="middle" fill="#e2e8f0" fontSize="10">
              {n.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export const NeuralNexusScene: React.FC<NeuralNexusSceneProps> = ({
  nodes,
  edges,
  selectedId,
  onSelect,
  includeTypes,
  highlightMode,
  highlightedIds,
  reducedMotion,
  force2D,
  resetSignal,
}) => {
  const [hovered, setHovered] = useState<GraphNode | null>(null);
  const [webglSupported] = useState(() => {
    try {
      const canvas = document.createElement("canvas");
      return !!(window.WebGLRenderingContext && (canvas.getContext("webgl") || canvas.getContext("experimental-webgl")));
    } catch {
      return false;
    }
  });

  const filteredNodes = useMemo(() => {
    const allowed = new Set(includeTypes);
    return nodes.filter((n) => {
      if (n.kind === "EvidenceUnknown") return allowed.has("Evidence");
      return allowed.has(n.kind);
    });
  }, [nodes, includeTypes]);

  const nodeMap = useMemo(() => new Map(filteredNodes.map((n) => [n.id, n])), [filteredNodes]);

  const filteredEdges = useMemo(
    () => edges.filter((e) => nodeMap.has(e.source) && nodeMap.has(e.target)),
    [edges, nodeMap]
  );

  if (filteredNodes.length === 0) {
    return (
      <div
        className="nexus-canvas-wrap"
        style={{ display: "flex", alignItems: "center", justifyContent: "center", padding: "24px" }}
      >
        <div style={{ textAlign: "center", color: "#94a3b8", fontSize: "0.85rem" }}>
          Neural Nexus environment is empty. Load the deterministic Demo Scenario or register entities in Mission Control.
        </div>
      </div>
    );
  }

  return (
    <div className="nexus-canvas-wrap">
      {!webglSupported || force2D ? (
        <Fallback2DCanvas
          nodes={filteredNodes}
          edges={filteredEdges}
          selectedId={selectedId}
          highlightedIds={highlightedIds}
          onSelect={onSelect}
        />
      ) : (
        <Canvas key={resetSignal} camera={{ position: [0, 3.5, 13.5], fov: 50 }} dpr={[1, 1.75]}>
          <color attach="background" args={["#040711"]} />
          <ambientLight intensity={0.65} />
          <pointLight position={[10, 12, 10]} intensity={1.1} color="#38bdf8" />
          <pointLight position={[-10, -8, -8]} intensity={0.5} color="#8b5cf6" />
          {!reducedMotion && <Stars radius={45} depth={25} count={900} factor={2.2} fade speed={0.4} />}

          {filteredEdges.map((edge) => {
            const src = nodeMap.get(edge.source);
            const dst = nodeMap.get(edge.target);
            if (!src || !dst) return null;
            const isActiveEdge =
              highlightMode !== "None" &&
              (highlightedIds.has(src.raw_id) || highlightedIds.has(dst.raw_id));
            return (
              <Line
                key={edge.id}
                points={[
                  [src.x, src.y, src.z],
                  [dst.x, dst.y, dst.z],
                ]}
                color={EDGE_COLORS[edge.relation] || "#64748b"}
                lineWidth={isActiveEdge ? 2.4 : 1.25}
                dashed={edge.relation === "UNKNOWN_DEPENDENCY" || edge.relation === "REPRODUCED_FROM"}
                dashSize={0.25}
                gapSize={0.14}
                transparent
                opacity={isActiveEdge ? 0.95 : 0.65}
              />
            );
          })}

          {filteredNodes.map((node) => {
            const isSel = node.raw_id === selectedId;
            const isHl = highlightedIds.has(node.raw_id);
            const dimmed = !!selectedId && !isSel && !isHl;
            return (
              <NodeMesh
                key={node.id}
                node={node}
                isSelected={isSel}
                isHighlighted={isHl}
                dimmed={dimmed}
                onSelect={onSelect}
                onHover={setHovered}
                reducedMotion={reducedMotion}
              />
            );
          })}

          <OrbitControls enableDamping dampingFactor={0.08} minDistance={4} maxDistance={28} />
        </Canvas>
      )}

      {hovered && (
        <div
          className="nexus-glass"
          style={{
            position: "absolute",
            bottom: 12,
            left: 12,
            padding: "8px 12px",
            borderRadius: 6,
            fontSize: "0.75rem",
            pointerEvents: "none",
          }}
        >
          <strong>{hovered.label}</strong> ({hovered.kind}) &middot; Status: <code>{hovered.status}</code>
        </div>
      )}
    </div>
  );
};
