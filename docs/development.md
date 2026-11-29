# Development

Use Node.js 22 or later. Run `npm ci`, then `npm run dev`. `npm run check` typechecks and runs the fish mechanics, schooling, geometry, optics, worker and opening-framing checks. `npm run build` creates the static app in `dist/` and checks its packaged assets. `npm run preview` serves that production build locally.

The production app fills the page with the scene. Left-drag, right-drag, touch-drag, or hold Shift while scrolling to orbit. Scroll with a mouse or trackpad, pinch, or middle-drag to zoom. Tap the water to disturb nearby fish. Space pauses, F feeds, and R restores the camera. Reduced-motion preferences start the scene paused. The only normal loading UI is the 2px bottom bar; a saved opening frame is present in the initial HTML and crossfades over 250ms after the first successful render. Simulation stays paused through this handoff.

Plain wheel events and touchscreen gestures go through OrbitControls. A two-finger touch gesture orbits with its midpoint and zooms with its span. Browsers can report the same wheel deltas for a smooth mouse wheel and a trackpad. Trackpad pinch works with ctrl-wheel events and Safari native gesture events, choosing one source when a browser emits both. Shift-scroll changes camera angles while preserving distance. Its smoothing is independent of the render rate, and reset, hidden tabs, and disposal clear pending movement.

The settings gear opens controls for pause, camera reset, water, fish, and rendering quality. The nearby speed button cycles through 1×, 2×, 4×, and 8×. In development, Settings also shows population and performance counters and offers local scene exports. The fast WebGL school reports submitted steps. Error diagnostics appear only in development. Production retains a concise error and Retry control if rendering fails.

Set `?fish=1000` in the address bar to put exactly 1,000 fish in the main tank. The other 17 pens hold 448 fish combined. The query accepts whole numbers from 0 to 10,000 and skips the default opening still. Debug shows both counts. `MAIN_TANK_FISH_COUNT` sets the default when there is no query override.

The simulations target 60 steps per second. Compare completed steps as well as frame rate because the simulation can fall behind while the scene still renders smoothly. At the default population the interactive worker checks alternating fish for neighbors and drives the fixed-length spine with a traveling wave. Add `&physics=detailed` on the dev server to run the original implicit muscle and fluid solver on CPU workers. [Detailed swimming model](foids.md)

Main-tank counts of 1,000 or more use detailed WebGPU physics when available. `school=gpu` selects it at lower counts, and `physics=gpu-detailed` explicitly requires it. This path keeps schooling, swimming history, and the articulated solver in GPU buffers. It sends packed poses to the existing WebGL renderer through asynchronous readback. If automatic WebGPU initialization fails, the detailed CPU solver uses the same population. Open `/?fish=4000` to try the detailed GPU school.

The detailed solver integrates pitch, bank, and vertical momentum from swimming forces. Try `/?fish=300&physics=gpu-detailed&restlessness=0.85` to follow individual climbs and banked turns. The low-count CPU mode uses the same spatial body model with a lighter lateral stroke.

Add `&physics=fast` to compare the earlier WebGL2 school at 1,000 or more fish. It samples a fixed number of neighbors and generates an approximate swimming wave in the same GPU context as the graphics.

The Swimming behavior controls in Debug tune speed bursts, restless excursions, changes in direction, and crossings. Restless fish pick a point ahead at another depth. Crossings sends fish toward a point across the center. In both cases the fish holds its destination as it turns and travels there, changes depth as it swims toward the point, then resumes schooling at the depth it reached. Each fish starts these episodes on its own seeded schedule. A setting of 0% turns off that addition. Slider changes are saved in the browser. Use `bursts`, `restlessness`, `turns`, and `crossings` in the address bar to load a setup, with values from 0 to 1. Editing a slider saves the resulting setup and clears its address bar overrides. Reset defaults restores 0.55, 0.45, 0.25, and 0.25.

The Debug controls for fish mesh, render resolution, and reflection resolution change rendering cost independently. They start at the full mesh and native pixel ratio. The address bar options are `fishDetail=full|medium|low`, `renderScale=0.5…1`, and `reflectionScale=0.25…1`. Mesh detail changes the tessellation of the body. Render resolution scales both the scene and its refraction buffer, and reflection resolution scales the mirror pass relative to that. Local still and video exports use their specified dimensions and full-resolution reflections. Underwater color uses depth-based absorption and scattering.

The initial HTML preloads the HDR as a CORS fetch and all three wood maps as CORS images, matching Three.js loader requests. Downloads start while JavaScript loads and the procedural scene is constructed. The environment is a 512×256 RGBE HDR with its dynamic range preserved; wood maps are 512×512 WebP. The opening still retains its 2880×960 resolution. The build enforces a 2 MB runtime budget and individual texture budgets.

To regenerate these derivatives from the original assets, install `cwebp` and run `node scripts/optimize-assets.mjs 7b9b8d2`. The script reads the original files from Git, filters the environment in linear radiance with spherical area weights, checks the RGBE round-trip error, and encodes the images. It always uses original inputs to avoid cumulative recompression.

To regenerate the opening, run the development server and open `/?opening`. This keeps the initial physical pose frozen. Open Settings and use Save opening still. The scene renders its own 2880×960 frame directly to `public/tanks/opening.webp` without HTML overlays. Save thumbnail renders a separate 2560×1440 frame to `media/thumbnail.webp`. A development-only local endpoint accepts fixed capture destinations. The opening camera and CSS cover scaling share the same crop through portrait, landscape and ultrawide layouts.

Recompress a newly captured opening still with `cwebp` at quality 82 before building so it meets the opening image budget.

Record preview exports 4.5 seconds of the live canvas at 1200×675 to ignored `.local/preview.mp4` or `.local/preview.webm`, depending on browser support. It captures the scene without HTML controls or audio; convert to H.264 for publishing.

The README intentionally contains only the app thumbnail. Asset authors and CC0 source links are in `public/tanks/CREDITS.txt`. The coupled fish model and its limits are documented in [foids.md](foids.md). Original user attachments are held under ignored `.local/inputs/` while publication is pending.
