import { Button, Group, SegmentedControl, Stack, Text } from "@mantine/core";
import { useRef } from "react";

// React escapes the YAML. Highlighting is visual only, taller parses the file.
function Code({ doc, change }) {
  const ink=useRef(null), gutter=useRef(null);
  const lines=doc.text.split("\n");
  return <div className="code">
    <pre ref={gutter}>{lines.map((_,i)=>i+1).join("\n")}</pre>
    <pre ref={ink} aria-hidden>{lines.map((line,i)=>{
      const [,indent,key,value,comment]=line.match(/^(\s*(?:-\s+)?)([\w-]+:)?([^#]*)(.*)$/);
      return <div key={i}>{indent}<b>{key}</b>{value}<i>{comment}</i>{"\n"}</div>;
    })}</pre>
    <textarea aria-label={doc.kind+" YAML"} value={doc.text} onChange={e=>change(e.target.value)}
      wrap="off" spellCheck={false} onScroll={e=>{
        ink.current.scrollTop=gutter.current.scrollTop=e.target.scrollTop;
        ink.current.scrollLeft=e.target.scrollLeft;
      }}/>
  </div>;
}

export default function Builder({ state, act, setState }) {
  const { documents, kind="course", inspection }=state;
  if (!documents) return null;
  const doc=documents[kind];
  function change(text) {
    const dirty=!doc.path || text!==(doc.original??doc.text);
    if (dirty!==doc.dirty) act("dirty-"+kind,dirty);
    setState(old=>({...old,inspection:null,documents:{...old.documents,
      [kind]:{...doc,text,dirty,original:doc.original??doc.text}}}));
  }
  return <Stack>
    <Group justify="space-between">
      <SegmentedControl style={{border:"1px solid var(--line)"}} data={Object.keys(documents).map(k=>({value:k,label:
        k[0].toUpperCase()+k.slice(1)+(documents[k].dirty?" *":"")}))}
        value={kind} onChange={kind=>setState(old=>({...old,kind}))}/>
      <Group gap={6}>
        <Button variant="default" onClick={()=>act("new-"+kind)}>New</Button>
        <Button variant="default" onClick={()=>act("open-"+kind)}>Open</Button>
        <Button variant="default" onClick={()=>act("copy-"+kind,doc.text)}>Save as</Button>
        <Button onClick={()=>act("save-"+kind,doc.text)}>{doc.sample?"Save a copy":"Save"}</Button>
      </Group>
    </Group>
    <Text size="sm" c="gray.4" title={doc.path}>{doc.name} {doc.sample && " · included example"}</Text>
    <Code key={kind+doc.path} doc={doc} change={change}/>
    <Group>
      <Button variant="default" onClick={()=>act("check")}>Check pair</Button>
      <Button onClick={()=>act("preview")}>Preview in 3D</Button>
      <Text size="sm" c="dimmed">{documents.course.name} · {documents.drone.name}</Text>
    </Group>
    {inspection && <section className="sheet">
      <Text c={inspection.ok?"green":"red"}>{inspection.ok?"Ready":"Check the pair"} · {inspection.plan}</Text>
      <pre style={{whiteSpace:"pre-wrap",overflowWrap:"anywhere"}}>{inspection.lines}</pre>
    </section>}
  </Stack>;
}
