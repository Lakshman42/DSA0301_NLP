"""
Haystack 2.x Compatible Directed Acyclic Graph (DAG) Pipeline Engine with Looping Support.
Designed for CorrectRAG: Self-Reflective Retrieval-Augmented Generation.
"""

from typing import Any, Dict, List, Optional, Callable, Set
import time
from pydantic import BaseModel, Field


class DAGNodeExecution(BaseModel):
    step: int
    node_id: str
    component_name: str
    action_type: str
    status: str  # "success", "rewriting", "filtered", "warning"
    inputs: Dict[str, Any] = Field(default_factory=dict)
    outputs: Dict[str, Any] = Field(default_factory=dict)
    duration_ms: float
    notes: Optional[str] = None


class PipelineGraph(BaseModel):
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]


class Component:
    """Base interface for all Haystack 2.x style pipeline components."""
    name: str = "BaseComponent"
    component_type: str = "generic"

    def run(self, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError("Components must implement the run() method.")


class Pipeline:
    """
    Direct graph pipeline engine modeling Haystack 2.0 orchestration.
    Supports branching, conditional routing, and iterative cycles (loops).
    """

    def __init__(self, name: str = "CorrectRAG_Pipeline", max_loops: int = 3):
        self.name = name
        self.max_loops = max_loops
        self.components: Dict[str, Component] = {}
        self.connections: List[Dict[str, str]] = []  # [{ "from_node": "...", "from_socket": "...", "to_node": "...", "to_socket": "..." }]
        self.execution_trace: List[DAGNodeExecution] = []

    def add_component(self, name: str, instance: Component) -> "Pipeline":
        if name in self.components:
            raise ValueError(f"Component '{name}' already exists in pipeline.")
        self.components[name] = instance
        return self

    def connect(self, sender: str, receiver: str, sender_socket: str = "output", receiver_socket: str = "input") -> "Pipeline":
        """Connect two components by socket names."""
        self.connections.append({
            "from_node": sender,
            "from_socket": sender_socket,
            "to_node": receiver,
            "to_socket": receiver_socket,
        })
        return self

    def get_graph_topology(self) -> PipelineGraph:
        """Returns the nodes and directed edges for UI visualizers."""
        nodes = []
        for name, comp in self.components.items():
            nodes.append({
                "id": name,
                "label": name,
                "type": getattr(comp, "component_type", "generic"),
                "description": getattr(comp, "__doc__", "") or comp.name
            })
        edges = []
        for conn in self.connections:
            edges.append({
                "id": f"{conn['from_node']}->{conn['to_node']}",
                "source": conn["from_node"],
                "target": conn["to_node"],
                "source_socket": conn["from_socket"],
                "target_socket": conn["to_socket"]
            })
        return PipelineGraph(nodes=nodes, edges=edges)

    def log_step(
        self,
        node_id: str,
        action_type: str,
        status: str,
        duration_ms: float,
        inputs: Dict[str, Any],
        outputs: Dict[str, Any],
        notes: Optional[str] = None
    ) -> DAGNodeExecution:
        step_idx = len(self.execution_trace) + 1
        comp = self.components.get(node_id)
        comp_name = comp.name if comp else node_id
        
        execution = DAGNodeExecution(
            step=step_idx,
            node_id=node_id,
            component_name=comp_name,
            action_type=action_type,
            status=status,
            inputs=inputs,
            outputs=outputs,
            duration_ms=round(duration_ms, 2),
            notes=notes
        )
        self.execution_trace.append(execution)
        return execution

    def reset_trace(self):
        self.execution_trace = []
