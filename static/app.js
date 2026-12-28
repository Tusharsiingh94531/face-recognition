"use strict";

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const THRESHOLD = Number(document.body.dataset.threshold);
const MARIGOLD = "#f5b81c", INK = "#14202b";

/* ---------- Server calls ---------- */

let sessionPromise = null;

function session() {
  const saved = sessionStorage.getItem("session");
  if (saved) return Promise.resolve(saved);
  sessionPromise ??= fetch("/api/session", { method: "POST" })
    .then((response) => {
      if (!response.ok) throw new Error("The server could not start a session. Try again.");
      return response.json();
    })
    .then((data) => {
      sessionStorage.setItem("session", data.session);
      return data.session;
    })
    .finally(() => { sessionPromise = null; });
  return sessionPromise;
}

async function api(path, options = {}, retry = true) {
  let token, response;
  try {
    token = await session();
    response = await fetch(path, { ...options, headers: { "X-Session": token } });
  } catch (error) {
    // fetch reports an unreachable server as a TypeError.
    throw error instanceof TypeError ? new Error("Can't reach the server. Check that it is running.") : error;
  }
  if (response.status === 401 && retry) {
    // The server forgot us (idle too long, or restarted): start again with nobody registered.
    if (sessionStorage.getItem("session") === token) sessionStorage.removeItem("session");
    showPeople([]);
    return api(path, options, false);
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "Something went wrong on the server.");
  return data;
}

/* ---------- Images ---------- */

// Shrink in the browser so uploads are quick and phone photos are the right way up.
function shrink(source, width, height, maxSide) {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function toJpeg(canvas) {
  return new Promise((done, fail) => {
    canvas.toBlob((blob) => (blob ? done(blob) : fail(new Error("Could not read that image."))), "image/jpeg", 0.9);
  });
}

async function openFile(file) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    throw new Error("This browser can't open that file. Try a JPG or PNG.");
  }
  const canvas = shrink(bitmap, bitmap.width, bitmap.height, 1280);
  bitmap.close();
  return canvas;
}

async function send(path, canvas, fields = {}) {
  const form = new FormData();
  for (const [key, value] of Object.entries(fields)) form.append(key, value);
  form.append("image", await toJpeg(canvas), "photo.jpg");
  return api(path, { method: "POST", body: form });
}

// Draw a square crop around a face, with a little room for hair and chin.
function drawCrop(target, photo, [x, y, w, h]) {
  const side = Math.max(w, h) * 1.3;
  const draw = target.getContext("2d");
  draw.clearRect(0, 0, target.width, target.height);
  draw.drawImage(photo, x + w / 2 - side / 2, y + h / 2 - side / 2, side, side, 0, 0, target.width, target.height);
}

// Draw the 128 numbers as bars. With a second set, it hangs below as a mirror image, and
// numbers with opposite signs are faded: those are the ones that pull the similarity down.
function drawPrint(canvas, top, bottom) {
  const density = window.devicePixelRatio || 1;
  const width = canvas.clientWidth * density, height = canvas.clientHeight * density;
  if (!width || !height) return;
  canvas.width = width;
  canvas.height = height;
  const draw = canvas.getContext("2d");
  draw.fillStyle = getComputedStyle(canvas).color;
  const half = bottom ? height / 2 - density : height;
  const step = width / top.length;
  const size = (value) => Math.max(0.04, Math.min(1, 0.5 + value * 2.2)) * half; // values are about -0.25 to 0.25
  top.forEach((value, i) => {
    if (bottom) draw.globalAlpha = value * bottom[i] > 0 ? 1 : 0.22;
    draw.fillRect(i * step, half - size(value), step * 0.7, size(value));
    if (bottom) draw.fillRect(i * step, height - half, step * 0.7, size(bottom[i]));
  });
}

/* ---------- The photo area: start screen, camera or photo ---------- */

class Stage {
  constructor(name, handlers) {
    this.root = $(`${name}-stage`);
    this.panel = $(name);
    this.handlers = handlers; // photo(canvas, turn), camera(turn), clear(), and guide: show the face outline
    this.video = this.root.querySelector("video");
    this.image = this.root.querySelector("img");
    this.canvas = this.root.querySelector("canvas");
    this.problem = this.root.querySelector(".problem");
    this.file = this.root.querySelector("input[type=file]");
    this.stream = null;
    this.result = null;
    this.turn = 0; // goes up whenever the current camera or photo is replaced

    this.panel.addEventListener("click", ({ target }) => {
      const action = target.closest("[data-do]")?.dataset.do;
      if (action === "camera") this.openCamera();
      if (action === "upload") this.file.click();
      if (action === "clear") this.clear();
    });
    this.file.addEventListener("change", () => {
      const [file] = this.file.files;
      this.file.value = "";
      if (file) this.openPhoto(file);
    });
    this.root.addEventListener("dragover", () => this.root.classList.add("dropping"));
    this.root.addEventListener("dragleave", (event) => {
      if (!this.root.contains(event.relatedTarget)) this.root.classList.remove("dropping");
    });
    this.root.addEventListener("drop", (event) => {
      this.root.classList.remove("dropping");
      const [file] = event.dataTransfer.files;
      if (file) this.openPhoto(file);
    });
    // Keep boxes on the faces when the window changes size.
    new ResizeObserver(() => { if (this.result) this.drawFaces(this.result); }).observe(this.root);
  }

  setState(state) {
    this.root.dataset.state = state;
    this.video.hidden = state !== "camera";
    this.image.hidden = state !== "photo";
    this.root.querySelector(".start").hidden = state !== "start";
    this.root.querySelector(".guide").toggleAttribute("hidden", !(state === "camera" && this.handlers.guide));
    this.canvas.hidden = true;
    this.result = null;
    this.problem.hidden = true;
    for (const button of this.panel.querySelectorAll("[data-for]")) button.hidden = button.dataset.for !== state;
  }

  reset() {
    this.turn += 1;
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
    this.video.srcObject = null;
    this.setState("start");
    return this.turn;
  }

  clear() {
    this.reset();
    this.handlers.clear();
  }

  fail(title, steps = []) {
    this.clear();
    const heading = document.createElement("strong");
    heading.textContent = title;
    this.problem.replaceChildren(heading);
    if (steps.length) {
      const list = document.createElement("ol");
      list.append(...steps.map((step) => Object.assign(document.createElement("li"), { textContent: step })));
      this.problem.append(list);
    }
    this.problem.hidden = false;
  }

  async openCamera() {
    this.clear();
    const turn = this.turn;
    if (!navigator.mediaDevices?.getUserMedia) {
      this.fail("The camera only works on localhost or an https link. Upload a photo instead.");
      return;
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 } } });
    } catch (error) {
      if (turn !== this.turn) return;
      if (error.name === "NotAllowedError") {
        this.fail("The browser is blocking the camera. Upload a photo, or allow the camera:", [
          "Click the icon left of the web address.",
          "Turn Camera on.",
          "Refresh this page.",
        ]);
      } else {
        this.fail("No camera is available. Close other apps that may be using it, or upload a photo.");
      }
      return;
    }
    if (turn !== this.turn) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    this.stream = stream;
    this.video.srcObject = stream;
    this.video.classList.toggle("mirrored", stream.getVideoTracks()[0].getSettings().facingMode !== "environment");
    await this.video.play().catch(() => {}); // rejects only if we were replaced meanwhile
    if (turn !== this.turn) return;
    this.setState("camera");
    this.handlers.camera?.(turn);
  }

  frame(maxSide) {
    return shrink(this.video, this.video.videoWidth, this.video.videoHeight, maxSide);
  }

  async openPhoto(file) {
    this.clear();
    const turn = this.turn;
    try {
      const photo = await openFile(file);
      if (turn === this.turn) await this.showPhoto(photo);
    } catch (error) {
      if (turn === this.turn) this.fail(error.message);
    }
  }

  async showPhoto(photo) {
    const turn = this.reset();
    const blob = await toJpeg(photo);
    if (turn !== this.turn) return;
    URL.revokeObjectURL(this.image.src);
    this.image.src = URL.createObjectURL(blob);
    await this.image.decode().catch(() => {}); // rejects only if we were replaced meanwhile
    if (turn !== this.turn) return;
    this.setState("photo");
    this.handlers.photo(photo, turn);
  }

  drawFaces(result) {
    this.result = result;
    const width = this.root.clientWidth, height = this.root.clientHeight, density = window.devicePixelRatio || 1;
    this.canvas.width = width * density;
    this.canvas.height = height * density;
    const draw = this.canvas.getContext("2d");
    draw.scale(density, density);
    draw.font = '700 16px "Schibsted Grotesk", system-ui, sans-serif';
    draw.textBaseline = "middle";
    // The photo is fitted inside the stage, so there may be empty space around it.
    const scale = Math.min(width / result.width, height / result.height);
    const offsetX = (width - result.width * scale) / 2, offsetY = (height - result.height * scale) / 2;
    const mirrored = !this.video.hidden && this.video.classList.contains("mirrored");
    const toX = (x) => offsetX + (mirrored ? result.width - x : x) * scale;
    const toY = (y) => offsetY + y * scale;

    for (const face of result.faces) {
      const [boxX, boxY, boxW, boxH] = face.box;
      const x = toX(mirrored ? boxX + boxW : boxX), y = toY(boxY), w = boxW * scale, h = boxH * scale;
      const known = Boolean(face.name);
      const outline = () => { draw.beginPath(); draw.roundRect(x, y, w, h, 8); draw.stroke(); };
      draw.setLineDash([]);
      draw.strokeStyle = "rgb(20 32 43 / .75)";
      draw.lineWidth = 6;
      outline();
      draw.setLineDash(known ? [] : [9, 7]);
      draw.strokeStyle = known ? MARIGOLD : "#fff";
      draw.lineWidth = 3;
      outline();
      draw.setLineDash([]);
      draw.lineWidth = 1.5;
      draw.strokeStyle = INK;
      draw.fillStyle = known ? MARIGOLD : "#fff";
      const dot = Math.max(1.5, Math.min(4, w / 30));
      for (const [pointX, pointY] of face.landmarks) {
        draw.beginPath();
        draw.arc(toX(pointX), toY(pointY), dot, 0, 7);
        draw.stroke();
        draw.fill();
      }
      let label = face.name ?? "Unknown";
      const room = Math.max(110, w * 1.4); // keep long names off the next person
      if (draw.measureText(label).width > room) {
        while (label && draw.measureText(`${label}…`).width > room) label = label.slice(0, -1);
        label = `${label.trimEnd()}…`;
      }
      const labelWidth = draw.measureText(label).width + 20;
      const left = Math.max(4, Math.min(x, width - labelWidth - 4));
      const top = y >= 40 ? y - 36 : y + 8;
      draw.fillStyle = known ? MARIGOLD : INK;
      draw.beginPath();
      draw.roundRect(left, top, labelWidth, 30, 6);
      draw.fill();
      draw.fillStyle = known ? INK : "#fff";
      draw.fillText(label, left + 10, top + 16);
    }
    this.canvas.hidden = false;
  }
}

for (const type of ["dragover", "drop"]) {
  // Without this, a photo dropped beside the stage would replace the page.
  window.addEventListener(type, (event) => event.preventDefault());
}

function say(element, text, isError = false) {
  if (element.textContent !== text) element.textContent = text;
  element.classList.toggle("error", isError);
}

/* ---------- Register ---------- */

const thumbnails = new Map(); // name -> face crop; kept in this page only
let people = [];
let photoToRegister = null;

const registerStage = new Stage("register", {
  guide: true,
  photo(photo) {
    photoToRegister = photo;
    $("name").focus();
  },
  clear() {
    photoToRegister = null;
    say($("register-message"), "");
    $("go-recognize").hidden = true;
  },
});

$("register-capture").addEventListener("click", () => registerStage.showPhoto(registerStage.frame(1280)));

$("register-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = $("register-message"), button = $("register-submit"), photo = photoToRegister;
  const name = $("name").value.trim().replace(/\s+/g, " ");
  if (!photo) {
    say(message, "Add a photo first. Use the camera or upload one.", true);
    return;
  }
  button.disabled = true;
  say(message, "Registering…");
  try {
    const data = await send("/api/people", photo, { name });
    const crop = Object.assign(document.createElement("canvas"), { width: 144, height: 144 });
    drawCrop(crop, photo, data.box);
    thumbnails.set(name, crop.toDataURL("image/jpeg", 0.85));
    showPeople(data.people);
    registerStage.clear();
    $("register-form").reset();
    say(message, `${name} is registered.`);
    $("go-recognize").hidden = false;
  } catch (error) {
    say(message, error.message, true);
  }
  button.disabled = false;
});

function showPeople(list) {
  people = list;
  $("people-empty").hidden = list.length > 0;
  $("nobody").hidden = list.length > 0;
  $("people").replaceChildren(...list.map(({ name, photos }) => {
    const row = $("person-row").content.cloneNode(true).firstElementChild;
    const thumb = row.querySelector(".thumb");
    if (thumbnails.has(name)) thumb.style.backgroundImage = `url("${thumbnails.get(name)}")`;
    else thumb.textContent = [...name][0].toUpperCase();
    row.querySelector(".who").textContent = name;
    row.querySelector(".count").textContent = photos === 1 ? "1 photo. A second one improves accuracy." : `${photos} photos`;
    const remove = row.querySelector("button");
    remove.setAttribute("aria-label", `Remove ${name}`);
    remove.addEventListener("click", async () => {
      try {
        const data = await api(`/api/people/${encodeURIComponent(name)}`, { method: "DELETE" });
        thumbnails.delete(name);
        showPeople(data.people);
        $("go-recognize").hidden = true;
        say($("register-message"), `${name} was removed.`);
      } catch (error) {
        say($("register-message"), error.message, true);
      }
    });
    return row;
  }));
  drawPeoplePrints();
}

function drawPeoplePrints() {
  document.querySelectorAll("#people .print").forEach((canvas, i) => drawPrint(canvas, people[i].print));
}

/* ---------- Recognize ---------- */

const recognizeStage = new Stage("recognize", {
  async photo(photo, turn) {
    say($("recognize-message"), "Looking for faces…");
    try {
      const result = await send("/api/recognize", photo);
      if (turn === recognizeStage.turn) showFaces(result, photo);
    } catch (error) {
      if (turn === recognizeStage.turn) recognizeStage.fail(error.message);
    }
  },
  async camera(turn) {
    try {
      while (turn === recognizeStage.turn) {
        const started = performance.now();
        const frame = recognizeStage.frame(640);
        const result = await send("/api/recognize", frame);
        if (turn !== recognizeStage.turn) return;
        showFaces(result, frame);
        await sleep(Math.max(0, 150 - (performance.now() - started)));
      }
    } catch (error) {
      if (turn === recognizeStage.turn) recognizeStage.fail(error.message);
    }
  },
  clear() {
    $("faces").replaceChildren();
    $("print-note").hidden = true;
    say($("recognize-message"), "Faces will be listed here.");
  },
});

function describe(face) {
  if (!face.closest) return "No one is registered to compare with.";
  const score = face.score.toFixed(2), needed = THRESHOLD.toFixed(2);
  return face.name
    ? `Similarity ${score} (${needed} needed)`
    : `Closest: ${face.closest}, ${score} (${needed} needed)`;
}

function showFaces(result, photo) {
  recognizeStage.drawFaces(result);
  // Left to right, so rows stay in place while people move a little.
  const faces = [...result.faces].sort((a, b) => a.box[0] - b.box[0]);
  const known = faces.filter((face) => face.name).length;
  say($("recognize-message"), faces.length === 0
    ? "No faces found. Try a clearer or closer photo."
    : `${faces.length} ${faces.length === 1 ? "face" : "faces"}, ${known} recognized.`);
  $("print-note").hidden = !faces.some((face) => face.closest_print);

  const list = $("faces");
  while (list.children.length > faces.length) list.lastElementChild.remove();
  while (list.children.length < faces.length) list.append($("face-row").content.cloneNode(true));
  faces.forEach((face, i) => {
    const row = list.children[i];
    drawCrop(row.querySelector(".thumb"), photo, face.box);
    const tag = row.querySelector(".tag");
    tag.textContent = face.name ?? "Unknown";
    tag.classList.toggle("known", Boolean(face.name));
    row.querySelector(".scale").hidden = !face.closest;
    row.querySelector(".fill").style.width = `${Math.max(0, Math.min(1, face.score)) * 100}%`;
    row.querySelector(".need").style.left = `${THRESHOLD * 100}%`;
    row.querySelector(".result").textContent = describe(face);
    const print = row.querySelector(".print");
    print.classList.toggle("pair", Boolean(face.closest_print));
    drawPrint(print, face.print, face.closest_print);
  });
}

/* ---------- Tabs ---------- */

const tabs = [...document.querySelectorAll("[role=tab]")];

function selectTab(tab) {
  if (tab.getAttribute("aria-selected") === "true") return;
  for (const stage of [registerStage, recognizeStage]) if (stage.stream) stage.clear();
  for (const other of tabs) {
    const selected = other === tab;
    other.setAttribute("aria-selected", selected);
    other.tabIndex = selected ? 0 : -1;
    $(other.getAttribute("aria-controls")).hidden = !selected;
  }
  if (tab.id === "tab-register") drawPeoplePrints();
}

tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (event) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    const next = tabs[(index + step + tabs.length) % tabs.length];
    next.focus();
    selectTab(next);
  });
});

$("go-recognize").addEventListener("click", () => { selectTab($("tab-recognize")); $("tab-recognize").focus(); });
$("go-register").addEventListener("click", () => { selectTab($("tab-register")); $("tab-register").focus(); });
window.addEventListener("resize", drawPeoplePrints);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawPeoplePrints);

api("/api/people").then((data) => showPeople(data.people)).catch((error) => registerStage.fail(error.message));
