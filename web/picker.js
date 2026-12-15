// The basemap supplies coordinates only. Never pass tiles or the browser key to the API.
window.setupSatellitePicker = function (api, onScene) {
  "use strict";
  const el = (id) => document.getElementById(id);
  const picker = el("picker"), provider = el("map-provider");
  const lat = el("map-lat"), lng = el("map-lng"), size = el("map-size");
  const status = el("map-status"), fetchStatus = el("fetch-status");
  const googleButton = el("load-google"), fetchButton = el("fetch-scene");
  let leaflet, googleMap, outline, googleOutline, loading = false;
  let point = { lat: Number(lat.value), lng: Number(lng.value) };

  function message(node, text, error = false) {
    node.textContent = text;
    node.classList.toggle("error", error);
  }

  function draw(recentre) {
    const dy = Number(size.value) * 5 / 111320;
    const dx = dy / Math.cos(point.lat * Math.PI / 180);
    const bounds = { north: point.lat + dy, south: point.lat - dy,
      west: point.lng - dx, east: point.lng + dx };
    if (provider.value === "google" && googleMap) {
      googleOutline.setBounds(bounds);
      if (recentre) googleMap.fitBounds(bounds, 45);
    } else if (leaflet) {
      outline.setBounds([[bounds.south, bounds.west], [bounds.north, bounds.east]]);
      if (recentre) leaflet.fitBounds(outline.getBounds(), { padding: [40, 40] });
    }
  }

  function choose(latitude, longitude, recentre = false) {
    if (loading) return;
    lat.value = latitude.toFixed(6);
    lng.value = longitude.toFixed(6);
    if (!el("locate").reportValidity()) return;
    point = { lat: Number(lat.value), lng: Number(lng.value) };
    message(fetchStatus, "");
    draw(recentre);
  }

  function showProvider() {
    const useGoogle = provider.value === "google";
    el("picker-google").hidden = !useGoogle || !googleMap;
    el("picker-esri").hidden = useGoogle && !!googleMap;
    el("google-setup").hidden = !useGoogle || !!googleMap;
    message(status, useGoogle && !googleMap ? "Esri remains visible until Google Maps is enabled." : "");
    if (!useGoogle || !googleMap) {
      if (!window.L) {
        message(status, "Esri map unavailable. Use coordinates or enable Google Maps.", true);
        return;
      }
      if (!leaflet) {
        leaflet = L.map("picker-esri", { worldCopyJump: true });
        L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
          maxZoom: 19, attribution: "Imagery © Esri, Maxar, Earthstar Geographics and the GIS User Community",
        }).addTo(leaflet);
        outline = L.rectangle([[point.lat, point.lng], [point.lat, point.lng]], { color: "#f2a33a", weight: 2, interactive: false }).addTo(leaflet);
        leaflet.on("click", (e) => choose(e.latlng.lat, e.latlng.wrap().lng));
      }
      leaflet.invalidateSize();
    }
    draw(true);
  }

  function source(map) {
    picker.hidden = !map;
    el("upload-grid").hidden = map;
    for (const [id, active] of [["source-map", map], ["source-upload", !map]]) {
      el(id).classList.toggle("active", active);
      el(id).setAttribute("aria-pressed", String(active));
    }
    if (map) showProvider();
  }
  el("source-map").onclick = () => source(true);
  el("source-upload").onclick = () => source(false);
  provider.onchange = showProvider;
  el("locate").onsubmit = (event) => {
    event.preventDefault();
    choose(Number(lat.value), Number(lng.value), true);
  };
  size.onchange = () => draw(true);

  googleButton.onclick = async () => {
    googleButton.disabled = true;
    let key = el("maps-key").value.trim();
    el("maps-key").value = "";
    if (!key) {
      try {
        const config = await api("/api/maps/browser-key", { headers: { "X-SRM-Picker": "1" } });
        key = config.key;
      } catch {
        // Remote clients can still enter their own browser key.
      }
    }
    if (!key) {
      googleButton.disabled = false;
      return message(status, "No local key available. Enter a Google Maps browser key or choose Esri.", true);
    }
    message(status, "Loading Google Maps…");
    const script = document.createElement("script");
    const fail = () => {
      googleMap = null;
      provider.value = "esri";
      showProvider();
      message(status, "Google Maps unavailable. Check the key, site restrictions and API access, then reload.", true);
    };
    window.gm_authFailure = fail;
    window.srmMapsReady = () => {
      const container = el("picker-google");
      container.hidden = false;
      googleMap = new google.maps.Map(container, {
        center: point, zoom: 14, mapTypeId: "satellite", streetViewControl: false,
        mapTypeControl: false, clickableIcons: false, tilt: 0,
      });
      googleOutline = new google.maps.Rectangle({ map: googleMap, clickable: false,
        strokeColor: "#f2a33a", fillColor: "#f2a33a", fillOpacity: 0.12, strokeWeight: 2 });
      googleMap.addListener("click", (e) => choose(e.latLng.lat(), e.latLng.lng()));
      showProvider();
    };
    script.onerror = fail;
    script.async = true;
    script.src = "https://maps.googleapis.com/maps/api/js?" +
      new URLSearchParams({ key, loading: "async", callback: "srmMapsReady" });
    document.head.appendChild(script);
  };

  fetchButton.onclick = async () => {
    if (loading || !el("locate").reportValidity()) return;
    choose(Number(lat.value), Number(lng.value));
    loading = true;
    const controls = [lat, lng, size, fetchButton, el("source-upload"), provider];
    controls.forEach((control) => { control.disabled = true; });
    message(fetchStatus, "Checking cloud cover and retrieving four bands…");
    try {
      const scene = await api("/api/scenes/from-map", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...point, size: Number(size.value) }),
      });
      message(fetchStatus, "");
      onScene(scene);
    } catch (err) {
      message(fetchStatus, err.message, true);
    } finally {
      loading = false;
      controls.forEach((control) => { control.disabled = false; });
    }
  };
};
