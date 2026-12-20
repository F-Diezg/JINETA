// The page (phase 18, step 1): the first recording's course in 3D, under a
// bar with its name. The recordings, drones and panels come in step 3.

import { Badge, Group, Loader, Paper, Text, Title } from "@mantine/core";
import { useEffect, useState } from "react";

import { get } from "./api.js";
import Scene from "./scene/Scene.jsx";

const POLL = 1000; // [ms] between asking the server for the first recording

/** The first recording's first course, asked for until there is one (a
 * training that has not written it yet); null meanwhile. */
function useFirstCourse() {
  const [course, setCourse] = useState(null);
  useEffect(() => {
    let stopped = false;
    let timer = null;
    async function ask() {
      try {
        const data = await get("/api/poll?known=0");
        if (data.recordings.length) {
          const found = await get("/api/course?index=0&course=0");
          if (!stopped) setCourse(found);
          return;
        }
      } catch {
        // the server is busy or gone: ask again
      }
      if (!stopped) timer = setTimeout(ask, POLL);
    }
    ask();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, []);
  return course;
}

export default function App() {
  const course = useFirstCourse();
  return (
    <>
      <div className="scene">{course && <Scene course={course} />}</div>
      <Paper
        withBorder
        shadow="md"
        px="md"
        py="xs"
        pos="fixed"
        top={12}
        left={12}
        style={{ backdropFilter: "blur(8px)", background: "rgba(16, 22, 31, 0.8)" }}
      >
        <Group gap="sm">
          <Title order={4} fw={800} lts={2}>
            JINETA
          </Title>
          <Badge variant="light">tribuna</Badge>
          {course ? (
            <Text size="sm" c="dimmed" data-testid="course-name">
              {course.name}
            </Text>
          ) : (
            <Group gap={8}>
              <Loader size="xs" />
              <Text size="sm" c="dimmed">
                Waiting for the first recording…
              </Text>
            </Group>
          )}
        </Group>
      </Paper>
    </>
  );
}
