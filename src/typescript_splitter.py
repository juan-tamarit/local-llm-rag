"""El troceado por AST de TypeScript y JavaScript, para el código del proyecto.

Está fuera de `src/processing/` porque estos archivos no se indexan: así no cambia
`index_version` ni hay que reindexar la biblioteca.
"""
from pathlib import Path

import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from src.embeddings.vector_store import chunk_to_payload
from src.ingestion.base import DocumentMetadata, ExtractedDocument, document_id_from_source
from src.processing.code_splitter import CodeSplitter

SCRIPT_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx")
CLASSES = ("class_declaration", "abstract_class_declaration", "class")
FUNCTIONS = ("function_declaration", "generator_function_declaration", "function_expression",
             "generator_function", "arrow_function")
VARIABLES = ("lexical_declaration", "variable_declaration")
_DEFINITIONS = (*CLASSES, *FUNCTIONS, "interface_declaration", "type_alias_declaration",
                "enum_declaration", "function_signature")
# Dónde llevan el nombre y el valor las funciones que no son una sentencia.
_NAMED_VALUES = {"pair": ("key", "value"), "public_field_definition": ("name", "value"),
                 "field_definition": ("property", "value"),
                 "assignment_expression": ("left", "right")}


def language_of(path: str) -> str:
    return "typescript" if path.lower().endswith((".ts", ".tsx")) else "javascript"


def parse(path: str, text: str) -> Node:
    """La raíz del árbol. La gramática TSX cubre también JavaScript y JSX."""
    grammar = (tree_sitter_typescript.language_typescript if path.lower().endswith(".ts")
               else tree_sitter_typescript.language_tsx)
    return Parser(Language(grammar())).parse(text.encode()).root_node


def node_text(node: Node) -> str:
    return node.text.decode(errors="replace").replace("\r\n", "\n")


def function_in(value: Node | None) -> Node | None:
    """La función o clase que es el valor, aunque vaya envuelta en llamadas (`memo(...)`)."""
    pending = [value] if value else []
    while pending:
        node = pending.pop(0)
        if node.type in FUNCTIONS or node.type in CLASSES:
            return node
        if node.type == "call_expression":
            arguments = node.child_by_field_name("arguments")
            pending += [node.child_by_field_name("function"), *arguments.named_children]
    return None


def _definition_name(node: Node) -> str | None:
    """El nombre si la sentencia es una definición que merece fragmento propio."""
    if node.type in _NAMED_VALUES:  # métodos y funciones con nombre de objetos y clases
        target, value = (node.child_by_field_name(f) for f in _NAMED_VALUES[node.type])
        return node_text(target) if target and function_in(value) else None
    inner = node
    if node.type == "export_statement":
        inner = node.child_by_field_name("declaration") or node.child_by_field_name("value")
        if inner is None:
            return None
        if node.child_by_field_name("value"):
            return "default" if function_in(inner) else None
    if inner.type == "ambient_declaration":
        inner = inner.named_children[0]
    if inner.type in VARIABLES:
        for declarator in inner.named_children:
            if declarator.type == "variable_declarator" and function_in(
                    declarator.child_by_field_name("value")):
                return node_text(declarator.child_by_field_name("name"))
        return None
    if inner.type not in _DEFINITIONS:
        return None
    name = inner.child_by_field_name("name")
    if name:
        return node_text(name)
    return "default" if node.type == "export_statement" else None  # un callback no es nada


def _wraps_definitions(function: Node) -> bool:
    """Si es el envoltorio de un script, `(function () { … })()`, con funciones o clases dentro."""
    body = function.child_by_field_name("body")
    if not any(_declares_function(child) for child in body.named_children):
        return False
    called = function
    while called.parent.type in ("parenthesized_expression", "member_expression"):
        called = called.parent  # `(…)()` y `(…).call(this)`
    return called.parent.type == "call_expression" and (
        called.parent.child_by_field_name("function") == called)


def _declares_function(statement: Node) -> bool:
    if statement.type in VARIABLES:
        values = [d.child_by_field_name("value") for d in statement.named_children]
        return any(v and v.type in (*FUNCTIONS, *CLASSES) for v in values)
    return statement.type in (*FUNCTIONS, *CLASSES)


class TypeScriptSplitter(CodeSplitter):
    """El mismo resultado que `CodeSplitter`, con la gramática de cada extensión."""

    def chunk(self, document: ExtractedDocument):
        grammar = (tree_sitter_typescript.language_typescript
                   if document.metadata.format == ".ts" else tree_sitter_typescript.language_tsx)
        self.parser = Parser(Language(grammar()))
        return super().chunk(document)

    def _extract_ast_nodes(self, node: Node, lines: list[str], parent_name: str | None = None
                           ) -> list[dict]:
        blocks = []
        pending = [(node, parent_name)]  # sin recursión: hay código muy anidado
        while pending:
            node, parent = pending.pop()
            name = (node_text(node.child_by_field_name("name"))
                    if node.type == "method_definition" else _definition_name(node))
            if not name and node.type in FUNCTIONS and not _wraps_definitions(node):
                continue  # un callback queda entero, como código suelto
            if not name:
                pending += [(child, parent) for child in reversed(node.named_children)]
                continue
            start, end = node.start_point[0], node.end_point[0]
            blocks.append({
                "content": "\n".join(lines[start:end + 1]), "start_line": start + 1,
                "end_line": end + 1, "parent": parent,
                "section": f"{parent}.{name}" if parent else name})
            inner = node.child_by_field_name("declaration") or node
            if inner.type in CLASSES:
                body = inner.child_by_field_name("body")
                pending += [(child, name) for child in reversed(body.named_children)]
        return blocks


def split(source: str, text: str) -> list[dict]:
    """Los fragmentos de un archivo del proyecto, como payloads."""
    document = ExtractedDocument(
        document_id_from_source(f"project:{source}"), source, "code", text,
        language_of(source), DocumentMetadata(Path(source).suffix.lower()))
    return [chunk_to_payload(chunk) for chunk in TypeScriptSplitter().chunk(document)]
