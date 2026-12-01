/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The trace the stand-in writes under SRDSIM_DEVICE_TRACE, for tools/trace_check.py.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "queue.h"

/*
 * The trace (SRDSIM_DEVICE_TRACE=FILE): one line per step that models/device/SrdDevice.tla names, so that
 * tools/trace_check.py can ask TLC whether what the stand-in did is a behaviour of the model. Every line is
 * one write to a file opened with O_APPEND, so lines from several processes never interleave, and each is
 * written before the step can cause another (a post before its first frame leaves, a placement before the
 * acknowledgement that completes it), so the file's order respects causality.
 *
 *   post SRC DST ID KIND PACKETS IMM    the sender posted operation ID (send, write or read)
 *   place SRC DST ID K                   the target placed packet K (from 1) of operation ID
 *   match SRC DST ID                     the target matched send ID to a receive
 *   ack SRC DST ID STATUS                the target acknowledged ID with device status STATUS
 *   rx SRC DST ID                        the target raised write ID's completion with immediate data
 *   tx SRC DST ID STATUS                 the sender completed ID with device status STATUS
 *
 * SRC and DST are DEVICE:QPN of the sending and the receiving QP.
 */
static int trace_fd = -1;
static pthread_once_t trace_once = PTHREAD_ONCE_INIT;

static void trace_open(void)
{
	const char *path = getenv("SRDSIM_DEVICE_TRACE");

	if (!path || !*path)
		return;
	trace_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
	if (trace_fd < 0)
		dlog("cannot open the trace %s: %s", path, strerror(errno));
}

void trace(const char *fmt, ...)
{
	char line[160];
	va_list ap;
	int n;

	pthread_once(&trace_once, trace_open);
	if (trace_fd < 0)
		return;
	va_start(ap, fmt);
	n = vsnprintf(line, sizeof(line) - 1, fmt, ap);
	va_end(ap);
	if (n < 0 || n >= (int)sizeof(line) - 1)
		return;
	line[n++] = '\n';
	if (write(trace_fd, line, (size_t)n) != n)
		dlog("trace write: %s", strerror(errno));
}
