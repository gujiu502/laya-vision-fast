"""Keep one Tesseract engine per language in the prediction process."""

import ctypes as c
import os
from threading import Lock
from weakref import finalize


LANGUAGES = {"ar": "ara", "en": "eng"}


def bind(library, name, result, *args):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = args
    return function


class TesseractReader:
    def __init__(self, executable, data):
        with os.add_dll_directory(str(executable.parent)):
            tess = c.CDLL(str(executable.with_name("libtesseract-5.dll")))
            lept = c.CDLL(str(executable.with_name("libleptonica-6.dll")))
        ptr = c.c_void_p
        self.create = bind(tess, "TessBaseAPICreate", ptr)
        self.delete = bind(tess, "TessBaseAPIDelete", None, ptr)
        self.init = bind(tess, "TessBaseAPIInit5", c.c_int, ptr, c.c_char_p, c.c_int, c.c_char_p,
                         c.c_int, ptr, c.c_int, ptr, ptr, c.c_size_t, c.c_int)
        self.mode = bind(tess, "TessBaseAPISetPageSegMode", None, ptr, c.c_int)
        self.set_image = bind(tess, "TessBaseAPISetImage2", None, ptr, ptr)
        self.get_text = bind(tess, "TessBaseAPIGetUTF8Text", ptr, ptr)
        self.delete_text = bind(tess, "TessDeleteText", None, ptr)
        self.clear = bind(tess, "TessBaseAPIClear", None, ptr)
        self.clear_adaptive = bind(tess, "TessBaseAPIClearAdaptiveClassifier", None, ptr)
        self.read_pix = bind(lept, "pixReadMem", ptr, c.c_char_p, c.c_size_t)
        self.delete_pix = bind(lept, "pixDestroy", None, c.POINTER(ptr))
        self.handles = {}
        self.data = data
        self.lock = Lock()

    def read(self, image_path, language):
        source = image_path.read_bytes()
        with self.lock:
            if language not in self.handles:
                name = LANGUAGES[language]
                trained = (self.data / (name + ".traineddata")).read_bytes()
                handle = self.create()
                if not handle:
                    raise RuntimeError("Unable to create a Tesseract engine")
                if self.init(handle, trained, len(trained), name.encode("ascii"), 1, None, 0, None, None, 0, 0):
                    self.delete(handle)
                    raise RuntimeError(f"Unable to load Tesseract language {language}")
                finalize(self, self.delete, handle)
                self.mode(handle, 6)
                self.handles[language] = handle
            handle = self.handles[language]
            pix = c.c_void_p(self.read_pix(source, len(source)))
            if not pix:
                raise ValueError(f"Tesseract could not decode {image_path}")
            text = None
            try:
                self.clear_adaptive(handle)
                self.set_image(handle, pix)
                text = self.get_text(handle)
                if not text:
                    raise RuntimeError("Tesseract could not extract text")
                return c.string_at(text)
            finally:
                if text:
                    self.delete_text(text)
                self.clear(handle)
                self.delete_pix(c.byref(pix))
