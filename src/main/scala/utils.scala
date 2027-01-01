package com.utils

import org.slf4j.{Logger, LoggerFactory}

object Utils {
  val logger = LoggerFactory.getLogger(Utils.getClass)

  def plotHeapMemory(label: String = ""): Unit = {
    val runtime       = Runtime.getRuntime
    val usageMB: Long = (runtime.totalMemory - runtime.freeMemory) / (1024 * 1024)
    System.out.println(s"[MEM] $label: $usageMB MB")

  }

  /**
   * Python str.splitlines() boundaries: 10 code points (CPython 3.12).
   *
   * Shared by every module that has to split lines exactly as Python does. "\r\n" is two code points, so a caller that
   * needs it to count as ONE line break must handle the pair itself.
   */
  def isPyLineBreak(codePoint: Int): Boolean = codePoint == '\n' ||
    codePoint == '\u000b' || codePoint == '\u000c' || codePoint == '\r' ||
    codePoint == '\u001c' || codePoint == '\u001d' || codePoint == '\u001e' ||
    codePoint == '\u0085' || codePoint == '\u2028' || codePoint == '\u2029'

  /**
   * Python str.isspace() — 29 BMP code points (CPython 3.12). Notes:
   *   - backslash u: represents unicode ID, code point, in hex.
   */
  def isPyWhitespace(codePoint: Int): Boolean = (codePoint >= '\u0009' && codePoint <= '\u000d') || // \t \n \v \f \r
    (codePoint >= '\u001c' && codePoint <= '\u001f') || // file/group/record/unit separators
    codePoint == ' ' || codePoint == '\u0085' || codePoint == '\u00a0' || codePoint == '\u1680' ||
    (codePoint >= '\u2000' && codePoint <= '\u200a') ||
    codePoint == '\u2028' || codePoint == '\u2029' || codePoint == '\u202f' || codePoint == '\u205f' || codePoint == '\u3000'

}
