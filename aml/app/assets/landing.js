// Keep handlers on the cover so they disappear when Streamlit opens the login.
(() => {
    const cover = document.querySelector(".clear-cover");
    const art = cover.querySelector(".cover-art");
    // The local image works on its own. Expose its layers for the hover effect.
    const image = art.querySelector("img");
    if (image) {
        const svg = new DOMParser().parseFromString(atob(image.src.split(",")[1]), "image/svg+xml");
        if (svg.documentElement.localName === "svg") image.replaceWith(svg.documentElement);
    }
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

    cover.querySelector(".cover-discover").onclick = () => {
        const about = document.getElementById("clear-about");
        about.focus({preventScroll: true});
        about.scrollIntoView({behavior: reduced.matches ? "instant" : "smooth"});
    };
})();
