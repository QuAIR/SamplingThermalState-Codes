-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import Lean

/-!
Read compiled proof terms, including private declarations, and export the
complete dependency graph reachable from every project declaration.
Policy and the literature allowlist are checked by `tools/audit.py`.
No theorem-name discovery or TeX numbering is inferred from source text.
-/

open Lean

namespace STSTrustAudit

def parseName (value : String) : Name :=
  (value.splitOn ".").foldl Name.str .anonymous

def owner (env : Environment) (name : Name) : String :=
  match env.getModuleIdxFor? name with
  | some index => env.header.moduleNames[index.toNat]!.toString
  | none => ""

def kind : ConstantInfo → String
  | .axiomInfo _ => "axiom"
  | .defnInfo _ => "definition"
  | .thmInfo _ => "theorem"
  | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quotient"
  | .inductInfo _ => "inductive"
  | .ctorInfo _ => "constructor"
  | .recInfo _ => "recursor"

def namesJson (names : Array Name) : Json :=
  toJson ((names.qsort Name.lt).map Name.toString)

def exportGraph (env : Environment) (modules : Array String) : Json := Id.run do
  let mut queue : Array Name := #[]
  for (name, _) in env.constants do
    if modules.contains (owner env name) then
      queue := queue.push name
  queue := queue.qsort Name.lt
  let projectNames := queue
  let mut seen : NameSet := {}
  let mut index := 0
  let mut nodes : Array Json := #[]
  let mut missing : Array Name := #[]
  while index < queue.size do
    let name := queue[index]!
    index := index + 1
    if seen.contains name then continue
    seen := seen.insert name
    match env.checked.get.find? name with
    | none => missing := missing.push name
    | some info =>
      let dependencies := info.getUsedConstantsAsSet.toArray.qsort Name.lt
      let body := info.value? (allowOpaque := true)
      nodes := nodes.push <| Json.mkObj [
        ("name", toJson name.toString),
        ("module", toJson (owner env name)),
        ("kind", toJson (kind info)),
        ("has_value", toJson body.isSome),
        ("type_dependencies", namesJson info.type.getUsedConstants),
        ("body_dependencies", namesJson (body.map Expr.getUsedConstants |>.getD #[])),
        ("dependencies", namesJson dependencies)]
      queue := queue ++ dependencies
  return Json.mkObj [
    ("modules", toJson modules),
    ("project_declarations", namesJson projectNames),
    ("missing_constants", namesJson missing),
    ("nodes", toJson nodes)]

end STSTrustAudit

def main (args : List String) : IO UInt32 := do
  match args with
  | [requestPath, outputPath] =>
    let text ← IO.FS.readFile requestPath
    let request ← IO.ofExcept (Json.parse text)
    let modules ← IO.ofExcept (request.getObjValAs? (Array String) "modules")
    initSearchPath (← findSysroot)
    let imports : Array Import := modules.map fun name =>
      { module := STSTrustAudit.parseName name, importAll := true }
    let env ← importModules imports {} (trustLevel := 0) (loadExts := false)
      (level := .private)
    IO.FS.writeFile outputPath (STSTrustAudit.exportGraph env modules).compress
    return 0
  | _ =>
    IO.eprintln "usage: lake env lean --run tools/Audit.lean REQUEST.json GRAPH.json"
    return 2
