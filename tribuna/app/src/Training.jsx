import { Button, Group, NativeSelect, NumberInput, Progress, SimpleGrid, Stack,
  Table, Text, TextInput, Title } from "@mantine/core";

export const defaults={preset:"Standard",steps:30720,workers:0,seed:0,name:"",replace:false,thrust:true};
const numeric=n=>Number(n).toLocaleString("en-US");
const clock=s=>s==null?"—":Math.floor(s/60)+"m "+Math.floor(s%60)+"s";
const rows=[
  ["Finished and stopped","finished"],["Mean lap (s)","seconds"],["Crashes","crashed"],
  ["Of which after finish","crashed_after_finish"],["Timeouts","timeout"],
  ["Of which after finish","timeout_after_finish"],["Minimum clearance (m)","clearance"]
];
function value(data,key) {
  const x=data[key];
  if(x==null) return "—";
  if(key==="finished") return x+" / "+data.n+" ("+(100*x/data.n).toFixed(1)+"%)";
  return ["seconds","clearance"].includes(key)?x.toFixed(3):x;
}

// The drones by thirds of thrust (runs from phase 20 on): whether the strong
// ones fly faster, which a mean over all of them hides.
const names=["Weakest","Middle","Strongest"];
function third(part) {
  if(!part || !part.n) return "—";
  return (100*part.finished/part.n).toFixed(0)+"%"+(part.seconds==null?"":" · "+part.seconds.toFixed(2)+" s");
}

function Comparison({data}) {
  return <>
    <Text size="sm">{data.validation_size} validation drones for selection · {data.measured} for measurement · {data.recorded} recorded</Text>
    {data.warning && <Text c="orange">{data.warning}</Text>}
    <Table striped>
      <Table.Thead><Table.Tr><Table.Th>Measurement</Table.Th><Table.Th>Teacher</Table.Th><Table.Th>Policy</Table.Th></Table.Tr></Table.Thead>
      <Table.Tbody>{rows.map(([label,key])=><Table.Tr key={key}>
        <Table.Td>{label}</Table.Td><Table.Td>{value(data.teacher,key)}</Table.Td>
        <Table.Td>{value(data.policy,key)}</Table.Td>
      </Table.Tr>)}
      {data.teacher.thirds && data.policy.thirds && names.map((name,i)=><Table.Tr key={name}>
        <Table.Td>{name} third by thrust</Table.Td><Table.Td>{third(data.teacher.thirds[i])}</Table.Td>
        <Table.Td>{third(data.policy.thirds[i])}</Table.Td>
      </Table.Tr>)}</Table.Tbody>
    </Table>
    <Text size="xs" c="dimmed">Time and clearance use successful laps. The selected agent has {numeric(data.agent_steps)} steps of its own.</Text>
  </>;
}

const stages={starting:"Starting",teacher:"Measuring teacher",imitation:"Copying teacher",ppo:"PPO",
  stopping:"Stopping after the current stage or update",evaluation:"Final measurement",
  publishing:"Saving the run",
  completed:"Completed",failed:"Failed",cancelled:"Cancelled · partial results",interrupted:"Interrupted"};
function Result({data,act,which}) {
  const percent=data.total ? data.steps/data.total*100 : 0;
  return <Stack className="sheet" gap="sm">
    <Group justify="space-between"><Title order={4}>{which==="opened"?"Opened run":"Training"} · {stages[data.stage]||data.stage||"No saved comparison"}</Title>
      <Text size="sm">{clock(data.active?data.wall:data.elapsed)}</Text></Group>
    <Text size="xs" c="dimmed" style={{overflowWrap:"anywhere"}}>{data.folder||data.target}</Text>
    {data.error && <Text c="red" style={{whiteSpace:"pre-wrap"}}>{data.error}</Text>}
    {data.total>0 && <>
      <Text size="sm">{data.drone} · {data.course} · {data.workers} workers · seed {data.seed}
        {data.thrust!=null && (data.thrust?" · each drone at its own pace":" · every drone at the weakest's pace")}</Text>
      <Progress value={percent} animated={data.active} size="md"/>
      <Text size="sm">{percent.toFixed(1)}% · {numeric(data.steps)} / {numeric(data.total)} steps · {data.updates} / {data.total_updates} updates
        {data.stage==="ppo" && " · estimated PPO left "+clock(data.remaining)}</Text>
      {data.validation && <Text size="sm">Latest validation · {data.validation} finished {data.lap!=null && " · "+data.lap.toFixed(2)+" s"}</Text>}
    </>}
    {data.teacher && data.policy && <Comparison data={data}/>}
    <Group gap="xs">
      {which==="job" && data.active && <Button color="red" variant="light" onClick={()=>act("stop")}>Stop training</Button>}
      {data.folder && <>
        <Button onClick={()=>act("watch",which)}>{data.active?"Watch live":"Watch results"}</Button>
        <Button variant="default" onClick={()=>act("folder",which)}>Open folder</Button>
        {data.stage==="completed" && <Button variant="default" onClick={()=>act("export",which)}>Export policy</Button>}
      </>}
    </Group>
  </Stack>;
}

export default function Training({state,act,setState}) {
  const {job,options,documents,report,settings=defaults}=state;
  if (!options) return null;
  const change=patch=>setState(old=>({...old,settings:{...settings,...patch}}));
  const steps=options.presets[settings.preset]??settings.steps;
  const updates=Math.ceil(steps/options.batch);
  return <Stack gap="lg">
    {job.stage!=="idle" && <Result data={job} act={act} which="job"/>}
    {report && report.folder!==job.folder && <Result data={report} act={act} which="opened"/>}
    {!job.active && <Stack className="sheet">
      <Group justify="space-between"><Title order={4}>New training</Title>
        <Button variant="subtle" onClick={()=>act("Builder")}>{documents.course.name} · {documents.drone.name}</Button>
      </Group>
      <SimpleGrid cols={2}>
        <NativeSelect label="Budget" value={settings.preset} data={[...Object.keys(options.presets),"Custom"]}
          onChange={e=>change({preset:e.target.value})}/>
        <NumberInput label="Requested steps" min={1} allowDecimal={false} value={steps}
          disabled={settings.preset!=="Custom"} onChange={steps=>change({steps})}/>
        <NativeSelect label="Workers" value={String(settings.workers)}
          data={[{label:"Automatic ("+options.automatic+")",value:"0"},...options.workers.map(String)]}
          onChange={e=>change({workers:Number(e.target.value)})}/>
        <NumberInput label="Seed" min={0} allowDecimal={false} value={settings.seed} onChange={seed=>change({seed})}/>
        <NativeSelect label="Pace" value={settings.thrust===false?"weakest":"own"}
          data={[{label:"Each drone's own (sees its thrust)",value:"own"},{label:"The weakest drone's (as before)",value:"weakest"}]}
          onChange={e=>change({thrust:e.target.value==="own"})}/>
        <TextInput label="Run name" placeholder="Use drone and course" value={settings.name} onChange={e=>change({name:e.target.value})}/>
        <NativeSelect label="Destination" value={settings.replace?"replace":"new"}
          data={[{label:"Create new run",value:"new"},{label:"Replace existing run",value:"replace"}]}
          onChange={e=>change({replace:e.target.value==="replace"})}/>
      </SimpleGrid>
      <Text size="sm">{numeric(updates*options.batch)} steps · {updates} full PPO updates · {settings.replace?"Confirmation required":"Numbered automatically if taken"}</Text>
      <Text size="xs" c="dimmed">{state.root} / runs · More steps do not guarantee a better policy.</Text>
      <Group><Button onClick={()=>act("start")}>Start training</Button>
        <Button variant="default" onClick={()=>act("Home")}>Cancel</Button>
        <Button variant="subtle" onClick={()=>act("open")}>Open run</Button>
      </Group>
    </Stack>}
  </Stack>;
}
