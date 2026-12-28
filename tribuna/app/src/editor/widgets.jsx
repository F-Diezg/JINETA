// What the course editor's panels and the hangar's share.

import { ActionIcon, NumberInput, Slider, Text, Tooltip } from "@mantine/core";
import { useEffect, useState } from "react";

/** A number with its slider: the slider shows it live, one step when let go; what
 * is typed counts on Enter or on leaving the field (the keys are the scene's again). */
export function Field({ label, unit = "m", value, min, max, step = 0.05, set }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  const keep = () => {
    const number = Number(draft);
    if (draft === "" || !Number.isFinite(number)) return setDraft(value);
    if (number !== value) set(Math.min(Math.max(number, min), max), false);
  };
  return (
    <div className="field">
      <Text size="xs" c="gray.4">
        {label}
      </Text>
      <Slider
        size="xs"
        label={null}
        thumbLabel={label}
        min={min}
        max={Math.max(max, min + step)}
        step={step}
        value={Math.min(Math.max(value, min), max)}
        onChange={(v) => set(v, true)}
        onChangeEnd={(v) => set(v, false)}
      />
      <NumberInput
        size="xs"
        aria-label={label}
        value={draft}
        onChange={setDraft}
        onBlur={keep}
        onKeyDown={(event) => event.key === "Enter" && event.target.blur()}
        suffix={unit === "°" ? "°" : ` ${unit}`}
        decimalScale={4}
        hideControls
      />
    </div>
  );
}

/** A button with a picture; what it does, in its tip. */
export function Icon({ label, children, ...props }) {
  return (
    <Tooltip label={label}>
      <ActionIcon size={30} variant="default" aria-label={label} {...props}>
        {children}
      </ActionIcon>
    </Tooltip>
  );
}
