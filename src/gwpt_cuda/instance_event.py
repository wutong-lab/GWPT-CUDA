"""Bind prior transforms to one explicit event configuration."""
import ast
import copy
from dataclasses import dataclass
import inspect
import textwrap
import types


@dataclass(frozen=True)
class EventConfiguration:
    bounds: tuple
    reference_frequency: float
    time_reference: str

    @classmethod
    def from_model(cls, model):
        contract = model.contract
        return cls(tuple(tuple(row) for row in contract['source_bounds']),
                   float(contract['reference_frequency']), contract['time_reference'])


class InstanceBounds(ast.NodeTransformer):
    def visit_Name(self, node):
        if node.id == 'BOUNDS':
            return ast.copy_location(ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()),
                                                   attr='bounds', ctx=node.ctx), node)
        return node


def bind_instance_prior(model):
    """Preserve expressions while replacing the legacy module-bound prior limits.

    Event waveform and sampler helper modules still have one-event-per-process
    semantics. This adapter gives the model's prior transforms explicit bounds.
    """
    model.configuration = EventConfiguration.from_model(model)
    model.bounds = model.configuration.bounds
    bound = []
    for name in ('physical_from_internal', 'internal_from_physical'):
        original = getattr(type(model), name)
        tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
        function = tree.body[0]
        function.decorator_list = []
        if name == 'internal_from_physical':
            function.args.args.insert(0, ast.arg(arg='self'))
        tree = InstanceBounds().visit(tree)
        ast.fix_missing_locations(tree)
        namespace = dict(original.__globals__)
        exec(compile(tree, f'<instance_event:{name}>', 'exec'), namespace)
        setattr(model, name, types.MethodType(namespace[name], model))
        bound.append(name)
    return {'bound_methods': bound, 'reference_frequency': model.configuration.reference_frequency,
            'time_reference': model.configuration.time_reference,
            'scope': 'instance-bound prior transforms; one event per process'}
