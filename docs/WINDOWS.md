# Jineta on Windows

## Use the portable folder

Extract the entire Jineta-portable.zip to a writable test directory. Keep
Jineta.exe and _internal together. Launch Jineta.exe as an ordinary user.
The portable build includes Python and the compiled viewer. Windows needs
Microsoft Edge WebView2 Runtime and .NET Framework 4.8. Install them from
Microsoft before going offline if the startup check fails. The application
is unsigned. Use a build from a trusted checkout.

The default workspace is ~/Documents/Jineta with courses, drones, runs and
policies. Choose workspace selects a different root for future files.
Preferences and up to ten recent items live in %LOCALAPPDATA%/Jineta.
A workspace change leaves existing files where they were.

## Build from the repository

Use 64-bit Python 3.13 on Windows. The repository already contains the
compiled page. A developer changing that page should rebuild it first
as explained in the README. From the repository root in PowerShell, with
the project's virtual environment activated, run

```powershell
python -m pip install -r requirements-build.txt
python -m tools.build_windows
```

The build checks the selected web engine, spawns a child to open the
samples, check a policy and find the packaged assets, and only then
writes dist/<timestamp>/Jineta-portable.zip. Each build has its own output
directory. To repeat the startup check from the extracted Jineta folder,
run the following command and expect exit code 0.

```powershell
(Start-Process -FilePath .\Jineta.exe -ArgumentList '--self-test' -Wait -PassThru).ExitCode
```

The portable edition draws the Iris from its shape while the original
model's redistribution terms remain uncertain. It includes the X500 model
with its BSD licence. Consult Help > Licences and review third-party terms
before public distribution.

## Acceptance checks on the target PC

1. On a PC without development tools, disconnect the network and open
   Jineta.exe from a path with spaces. Confirm one window, five native
   menus and working Guide, Controls, Licences and About dialogs.
2. Open Builder. Start with first_course.yaml and x500.yaml. Change the
   first gate width from 1.6 to 1.7 m. Save a copy, check the pair and
   preview in 3D. Try H, T and R. Return and enter an invalid width.
   Save and check that the error identifies the file and gate. Restore
   the valid value. Try cancelling a file dialog and closing a dirty editor.
   Then open Course. Choose New > Empty room. Click Square gate and the floor;
   drag a Round gate from the palette onto the floor. Move one, raise it by its
   arrows, turn it by the ball on its ring. Drag a Column into a gate: both turn
   red and the bar says why; Ctrl+Z brings it back. Press Fly and close the
   window while the teacher flies: it asks about the unsaved course at once.
   Again, save with Ctrl+S and find the same course in Builder.
   Then open Hangar with x500.yaml: it says it was not built there. Start from
   10 inch. Drag the computer on the top plate and watch the centre of mass;
   press F: it goes under, over the battery, both turn red and the bar says why.
   Ctrl+Z. Click a Load, change its weight, then a 14 in motor: it says it does
   not fit. Undo. A 5.1 in motor and the 6S 6000 mAh battery: "Nothing wrong", and a
   grey note under it that the propeller is small. Undo twice, save, press Fly, and Fly
   again in Course. Change a gain of that file in Builder, save, and Hangar tells that
   its gains are not the parts' numbers.
   In Hangar, open each of the five sizes, turn it and bring it close: the carbon's
   weave, the windings inside the motors and the plates' openings are to be seen, and
   it turns smoothly. In Course, Fly shows the same drone, sixteen times; after a
   training of it, Run shows its 64 as smoothly as the X500's.
3. Restart to use the original samples. Select Training, Custom, 1 step,
   2 workers, seed 0. Expect one complete update of 30,720 steps. Watch
   live. Processes in Task Manager must stay in the background. Check the
   teacher, training and policy recordings, the 64-drone list, the charts
   and the ability to return to Training while the job runs.
4. Check the final warning against the two finish counts. Open the folder,
   export a policy and reopen the run from Home after restarting. Compare
   the saved report with jineta/summary.json. Check that the exported
   .npz and the run's policy.npz have identical Get-FileHash values.
5. Start again with the same name. The new folder should be numbered.
   Press Stop during training, wait for the boundary and verify that
   partial results remain. Try Replace on the completed run and cancel
   the confirmation. Confirm the original is intact. Try closing a window
   with a training in progress, first declining and then accepting.
   Wait for all Jineta processes to exit. If the OS kills a trainer, a
   sibling .jineta-lock can remain. Check for active processes and use a
   fresh name while investigating. Never delete an active reservation.
6. Open Jineta.exe again with the window open. Expect a message that it
   is already open and no second window. Close the first one and check
   that Jineta opens again.
7. Move a recent YAML and try opening it. Expect a clear error. Reopen
   the previous run. Record any problems with native dialogs, rendering,
   missing files or additional windows.

## Choose a worker count from measurements

Run this separate, longer experiment from the development checkout with
the computer on mains power. It needs Playwright and Edge or Chrome.
Keep the browser visible and avoid other loads. This starts six Quick
trainings. Allow time and disk space for all six.

```powershell
.\.venv\Scripts\python.exe -m tools.benchmark_windows
```

The order is 4, 8, 16 then 16, 8, 4 workers. All use the original X500,
first course, seed 0, 737,280 PPO steps, the same measuring drones and one
OpenBLAS thread per process. The live browser repeats the 64 teacher laps
at 1280 by 720. The script prints the location of timings.csv under runs
and flushes each result immediately. Frame samples count visible animation
callbacks with all models loaded. FPS measures their rate. The 95th
percentile interval in milliseconds helps spot stalls. This is a browser
responsiveness check. Repeat the interactive checks in WebView2.

Report both times per worker count, frame rates, long frame intervals,
finish counts, CPU, GPU and any input lag. Check that the comparisons
agree before interpreting differences. Prefer the quickest repeatable
setting that keeps the viewer responsive. Repeat close results before
changing the automatic limit of four (`taller.train.MOST_WORKERS`).

To see where the time of one update goes, simulating or learning, without
the viewer, run `python -m tools.where_time_goes` (a few minutes).
