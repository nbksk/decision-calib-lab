"""Validate YAML node graphs before constructing mappings."""

from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode


def mapping_error(node: MappingNode) -> str | None:
    """Reject duplicate and nonstring keys before mapping construction.

    Domain mappings use string keys exclusively. YAML merge keys are
    unsupported because they can silently overwrite explicit entries.
    """
    keys = tuple(key for key, _ in node.value)
    if not all(is_string_key(key) for key in keys):
        return "YAML mapping keys must be strings; merge keys are unsupported"
    return duplicate_key_error(keys)


def duplicate_key_error(keys: tuple[Node, ...]) -> str | None:
    """Check the uniqueness of already validated string keys."""
    names = tuple(key.value for key in keys if isinstance(key, ScalarNode))
    return "Duplicate YAML key" if len(names) != len(set(names)) else None


def is_string_key(node: Node) -> bool:
    """Recognize a scalar with the YAML string tag."""
    return isinstance(node, ScalarNode) and node.tag == "tag:yaml.org,2002:str"


def children(node: Node) -> tuple[Node, ...]:
    """Return nested value nodes for a mapping or sequence.

    Mapping keys are checked separately.
    Scalars have no children to inspect.
    """
    if isinstance(node, MappingNode):
        return tuple(value for _, value in node.value)
    if isinstance(node, SequenceNode):
        return tuple(node.value)
    return ()


def yaml_node_error(node: Node, ancestors: frozenset[int] = frozenset()) -> str | None:
    """Detect duplicate mapping keys and recursive aliases in a YAML graph.

    Ancestor identities detect cycles while allowing ordinary shared aliases.
    Every mapping is inspected before its values are traversed.
    """
    if id(node) in ancestors:
        return "Recursive YAML alias"
    if isinstance(node, MappingNode):
        error = mapping_error(node)
        if error:
            return error
    return child_error(node, ancestors | {id(node)})


def child_error(node: Node, path: frozenset[int]) -> str | None:
    """Return the first error in a node's descendants."""
    return next(
        (error for child in children(node) if (error := yaml_node_error(child, path))),
        None,
    )
