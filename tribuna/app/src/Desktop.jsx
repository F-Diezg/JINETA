import { AppShell, Button, Group, Modal, NavLink, Table, Text, Title } from "@mantine/core";
import { IconBook, IconBooks, IconChevronRight, IconDrone, IconFileCode, IconFolder, IconHome,
  IconPlayerPlay, IconRoute, IconStack2, IconWaveSine } from "@tabler/icons-react";
import { useEffect, useRef, useState } from "react";
import Training, { defaults } from "./Training.jsx";
import Builder from "./Builder.jsx";
import App from "./App.jsx";
import CourseEditor, { KEYS } from "./editor/CourseEditor.jsx";
import Hangar, { HANGAR_KEYS } from "./hangar/Hangar.jsx";
import Library from "./Library.jsx";
import { view } from "./store.js";
import "./desktop.css";

const screens = { Home: IconHome, Course: IconStack2, Hangar: IconDrone, Library: IconBooks, Builder: IconFileCode, Preview: IconRoute,
  Training: IconWaveSine, Run: IconPlayerPlay };
const help = {
  Guide: "Start in Course: take gates and obstacles from the palette, put them in the room and press Fly to see the teacher try it. Hangar puts a drone together from parts and tells what it weighs and can do. Library has real drones to compare and to fly. Builder has the same course, and the drone, as text. Save your changes, then check the pair and inspect the planned path in Preview. In Training, choose a budget and start a run. Open the run to watch laps and compare the final policy with the teacher.",
  Controls: "Drag to orbit · Scroll to zoom · R to frame the room · G to follow · H for collision spheres · T for the plan · P for panels. In Run, press Space to pause, arrows to change recording, C for the next course, K or L to change speed, Home or End to jump.",
  "Course keys": KEYS.replaceAll(" · ", "\n"),
  "Hangar keys": HANGAR_KEYS.replaceAll(" · ", "\n"),
  About: "Jineta · Indoor drone simulator\nBuild courses, train a policy and replay flights locally.\n© 2026 F-Diezg · MIT",
};
const current = () => Object.keys(screens).find(k => "#/" + k.toLowerCase() === location.hash) || "Home";
function navigate(name) {
  location.hash = "/" + name.toLowerCase();
}

function Home({ state, act }) {
  const { course,drone }=state.documents ?? {};
  const start=[
    [IconStack2,"Build a course","Gates and obstacles in a 3D room","Course"],
    [IconDrone,"Build a drone","Frame, motors, battery and load","Hangar"],
    [IconBooks,"Choose a real drone","Compare those that come with Jineta","Library"],
    [IconFileCode,"Open Builder","The course and the drone as text","Builder"],
    [IconWaveSine,"Train a policy","For the course and the drone open now","Training"],
    [IconPlayerPlay,"Open run","Watch a training's laps and its results","open"],
  ];
  return <div className="home">
    <section>
      <Title order={5}>Start</Title>
      {start.map(([Icon,label,words,action])=>
        <NavLink component="button" key={label} leftSection={<Icon size={20} stroke={1.5}/>} label={label}
          description={words} onClick={()=>act(action)}/>)}
      <Title order={5} mt="xl">Open now</Title>
      <Table withRowBorders={false} verticalSpacing={4}><Table.Tbody>
        <Table.Tr><Table.Td c="dimmed" w={80}>Course</Table.Td><Table.Td>{course?.name}{course?.dirty && " *"}</Table.Td></Table.Tr>
        <Table.Tr><Table.Td c="dimmed">Drone</Table.Td><Table.Td>{drone?.name}{drone?.dirty && " *"}</Table.Td></Table.Tr>
      </Table.Tbody></Table>
    </section>
    <section>
      <Title order={5}>Recent files</Title>
      {state.recent?.length ? state.recent.map((file,i) =>
        <NavLink component="button" key={i} label={file.name} description={file.kind + (file.exists ? "" : ", missing")}
          rightSection={<IconChevronRight size={16}/>} onClick={() => act("recent", i)}/>)
        : <Text size="sm" c="dimmed" py="sm">Courses, drones and runs you open will appear here.</Text>}
      <Group mt="xl" justify="space-between" wrap="nowrap">
        <Text size="xs" c="dimmed" style={{overflowWrap:"anywhere"}}>{state.root}</Text>
        <Button variant="default" leftSection={<IconFolder size={16}/>}
          onClick={() => act("workspace")}>Choose workspace</Button>
      </Group>
    </section>
  </div>;
}

// Menus and buttons take the same route through Python. Queue native dialogs.
export default function Desktop() {
  const [screen,setScreen] = useState(current);
  const [state,setState] = useState({});
  const [dialog,setDialog] = useState(null);
  const queue = useRef(Promise.resolve());
  function act(action, arg = null) {
    if (action==="start") arg=state.settings??defaults;
    if (screens[action]) return navigate(action);
    if (help[action]) return setDialog([action,help[action]]);
    queue.current = queue.current.then(async () => {
      const result = await window.pywebview.api.call(action === "Licences" ? "licences" : action, arg);
      if (result.error) return setDialog(["Cannot complete action", result.error]);
      setState(old => {
        const next={ ...old,...result };
        if (result.document) {
          next.kind=result.document.kind;
          next.documents={...old.documents,[next.kind]:result.document};
        }
        return next;
      });
      if (result.text) setDialog([action, result.text]);
      // Course, Hangar and Builder show the same pair: a file opened from one
      // stays there (a new drone goes where it is made: Hangar or Builder), and so
      // does one taken from the library, unless it is to be opened.
      const doc=result.document;
      const stay=!arg?.go && doc && (doc.kind==="course" ? ["Course","Builder"] :
        doc.path ? ["Course","Hangar","Library","Builder"] : []).includes(current());
      if (result.screen && !stay) navigate(result.screen);
    }).catch(error => setDialog(["Desktop connection", String(error)]));
    return queue.current;
  }
  const command = useRef(act);
  command.current = act;
  useEffect(() => {
    const menu = event => command.current(event.detail);
    const change = () => setScreen(current());
    const ready = () => command.current("state");
    if (window.pywebview?.api) ready();
    window.addEventListener("pywebviewready",ready);
    window.addEventListener("jineta",menu);
    window.addEventListener("hashchange",change);
    return () => {
      window.removeEventListener("pywebviewready",ready);
      window.removeEventListener("jineta",menu);
      window.removeEventListener("hashchange",change);
    };
  },[]);
  useEffect(()=>{
    if(!state.job?.active) return;
    let cancelled=false, timer;
    function poll() {
      command.current("status").finally(()=>{
        if(!cancelled) timer=setTimeout(poll,750);
      });
    }
    timer=setTimeout(poll,500);
    return ()=>{cancelled=true; clearTimeout(timer);};
  },[state.job?.active]);
  const props = { state, act, setState };
  return <>
    <Modal opened={!!dialog} onClose={() => setDialog(null)} title={dialog?.[0]} size="lg"
      closeButtonProps={{"aria-label":"Close"}}>
      <Text style={{whiteSpace:"pre-wrap",overflowWrap:"anywhere"}}>{dialog?.[1]}</Text>
    </Modal>
    {screen === state.view ? <Viewer key={state.revision} {...props}/> :
    <AppShell navbar={{ width:76, breakpoint:0 }} className="desktop">
      <AppShell.Navbar className="rail">
        <div className="mark"><IconDrone size={24} stroke={1.5}/><Title order={6}>Jineta</Title></div>
        {Object.entries(screens).map(([name,Icon]) => <NavLink component="button" key={name}
          active={screen===name} label={name} leftSection={<Icon size={20} stroke={1.5}/>} onClick={() => act(name)}/>)}
        <NavLink component="button" mt="auto" leftSection={<IconBook size={20} stroke={1.5}/>} label="Guide" onClick={() => act("Guide")}/>
      </AppShell.Navbar>
      <AppShell.Main>{screen==="Course" ? <CourseEditor {...props}/> :
        screen==="Hangar" ? <Hangar {...props}/> : <div className="desk">
        <Title className="head" order={4}>{screen}</Title>
        {screen==="Training" && <Training {...props}/>}
        {screen==="Builder" && <Builder {...props}/>}
        {screen==="Home" && <Home {...props}/>}
        {screen==="Library" && <Library {...props}/>}
        {screen==="Run" && <Button onClick={() => act("open")}>Open run</Button>}
        {screen==="Preview" && <Button onClick={() => act("preview")}>Preview course</Button>}
      </div>}</AppShell.Main>
    </AppShell>}
  </>;
}

function Viewer({ act,state }) {
  useEffect(() => () => {
    view.set({ course:null, panels:true, charts:false, follow:false, hitbox:false, plan:true });
  },[]);
  return <>
    <App desktop/>
    <Group className="viewer-links" gap={4}>
      <Button variant="default" size="xs" onClick={() => act("Home")}>Home</Button>
      <Button variant="default" size="xs" onClick={() => act("Course")}>Course</Button>
      <Button variant="default" size="xs" onClick={() => act("Builder")}>Builder</Button>
      <Button variant="default" size="xs" onClick={() => act("Training")}>Training</Button>
      <Button variant="default" size="xs" onClick={()=>act("Controls")}>Keys</Button>
      {state.job?.active && <Text size="xs" c="steel.3">
        {state.job.stage==="ppo" ? "PPO "+state.job.updates+"/"+state.job.total_updates : state.job.stage}
      </Text>}
      {state.view==="Run" && state.hasRun &&
        <Button variant="default" size="xs" onClick={()=>act("report","opened")}>Report</Button>}
    </Group>
  </>;
}
