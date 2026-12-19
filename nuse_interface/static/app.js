// Shows the "Nuse is reading..." screen while a form is being processed,
// and asks for confirmation before deleting.
document.addEventListener('DOMContentLoaded', function () {
    var overlay = document.getElementById('overlay');
    var overlayText = document.getElementById('overlay-text');

    document.querySelectorAll('form[data-analyzing], form[data-confirm]').forEach(function (form) {
        form.addEventListener('submit', function (event) {
            if (form.dataset.confirm && !window.confirm(form.dataset.confirm)) {
                event.preventDefault();
                return;
            }
            if (form.dataset.analyzing) {
                overlayText.textContent = form.dataset.analyzing;
                overlay.classList.add('show');
                // stop accidental double clicks while Nuse is working
                setTimeout(function () {
                    form.querySelectorAll('button[type=submit]').forEach(function (b) { b.disabled = true; });
                }, 0);
            }
        });
    });

    // coming back with the browser's Back button: hide the screen again
    window.addEventListener('pageshow', function (event) {
        if (event.persisted) {
            overlay.classList.remove('show');
            document.querySelectorAll('button[type=submit]').forEach(function (b) { b.disabled = false; });
        }
    });
});
