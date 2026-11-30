"""
The 3D bridge scene (static/bridge.js), rendered with three.js.

Both scripts are served locally from ``static/`` (``server.enableStaticServing``), so
CiteBridge loads no code from the internet. Streamlit serves .js as text/plain, which
browsers refuse as a module, so the loader fetches the text and imports it from a Blob.
If WebGL or loading fails, the panel simply keeps its background.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

_SCENE = Path(__file__).resolve().parents[2] / "static" / "bridge.js"

_TEMPLATE = """<!doctype html><html><head><style>
html,body{margin:0;height:100%;background:__BG__;overflow:hidden}
#wrap{position:absolute;inset:0;border-radius:__RADIUS__px;overflow:hidden;background:__BG__}
canvas{width:100%;height:100%;display:block}
</style></head><body><div id="wrap" aria-hidden="true"><canvas id="c"></canvas></div>
<script type="module">
const origin = (location.origin && location.origin !== "null") ? location.origin : parent.location.origin;
async function load(path) {
  const text = await (await fetch(origin + path)).text();
  return import(URL.createObjectURL(new Blob([text], { type: "text/javascript" })));
}
try {
  const THREE = await load("/app/static/vendor/three.module.min.js");
  const { mount } = await load("/app/static/bridge.js?v=__VERSION__");
  mount(THREE, document.getElementById("c"), { variant: "__VARIANT__" });
} catch (e) { console.warn("CiteBridge scene unavailable:", e); }
</script></body></html>"""

# The hero panel is navy tinted toward the brand hue, never pure black.
_BACKGROUNDS = {"hero": "radial-gradient(120% 90% at 30% 20%, #1f4670 0%, #13304f 55%, #0d2137 100%)",
                "emblem": "transparent"}


def bridge(variant: str = "hero", height: int = 480, radius: int = 14) -> None:
    version = str(int(_SCENE.stat().st_mtime)) if _SCENE.exists() else "0"   # bust the browser cache on edits
    html = (_TEMPLATE.replace("__BG__", _BACKGROUNDS[variant])
            .replace("__RADIUS__", str(radius if variant == "hero" else 0))
            .replace("__VARIANT__", variant).replace("__VERSION__", version))
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:   # Streamlit releases before st.iframe existed
        import streamlit.components.v1 as components
        components.html(html, height=height)
