/*
 * Loader stubs for libX11.so.6 / libXext.so.6.
 *
 * open3d's `pybind` extension is linked against X11 and GLX even for purely
 * headless use (geometry / io / TSDF integration).  This container has no X11 at
 * all and apt is blocked by the proxy, so `import open3d` dies inside dlopen
 * before any Python runs.  Nothing in the headless code path actually talks to a
 * display, so a stub library carrying the referenced entry points is enough to
 * let the loader finish.
 *
 * Two groups of symbols:
 *   - referenced by open3d's pybind.so directly (XFlush, XSendEvent)
 *   - referenced by NVIDIA's libGLX.so.0, which pybind pulls in (the Xlib
 *     internals below; `nm -D --undefined-only libGLX.so.0 | grep '^_\?X'`)
 *
 * Reaching any of them means something tried to open a display: fail loudly
 * rather than pretend it worked.
 *
 * Build: see build_stubs.sh
 */

#include <stdio.h>
#include <stdlib.h>

static void x11_stub_die(const char *name) {
    fprintf(stderr,
            "X11 stub: %s() was called, but this container has no display and "
            "only loader stubs for libX11/libXext. Use the headless open3d API "
            "(io / geometry / pipelines), not the visualiser.\n",
            name);
    abort();
}

/* One no-op-then-abort function per symbol; the loader only cares about the
 * name, so a single variadic-free signature works for all of them. */
#define X11_STUB(symbol)               \
    long symbol(void) {                \
        x11_stub_die(#symbol);         \
        return 0;                      \
    }

/* used by open3d/cpu/pybind*.so */
X11_STUB(XFlush)
X11_STUB(XSendEvent)

/* used by libGLX.so.0 */
X11_STUB(XAddExtension)
X11_STUB(XESetCloseDisplay)
X11_STUB(XFree)
X11_STUB(XQueryExtension)
X11_STUB(XScreenCount)
X11_STUB(_XAsyncErrorHandler)
X11_STUB(_XDeqAsyncHandler)
X11_STUB(_XEatData)
X11_STUB(_XError)
X11_STUB(_XFlush)
X11_STUB(_XRead)
X11_STUB(_XReply)
