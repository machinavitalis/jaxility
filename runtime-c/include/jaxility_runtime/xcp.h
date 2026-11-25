/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 The Jaxility Authors
 *
 * jaxility_runtime/xcp.h — an XCP on TCP slave for the deployed loop.
 *
 * Compiled into the runtime only when it is built with JX_RUNTIME_XCP
 * (jaxility.runtime.build_runtime_archive(..., xcp=True)); off by
 * default. The subset is the step server's (jaxility.tunable): CONNECT,
 * DISCONNECT, GET_STATUS, SYNCH, SET_MTA, UPLOAD, SHORT_UPLOAD, DOWNLOAD,
 * GET_DAQ_PROCESSOR_INFO and one dynamic DAQ list with one ODT, sampled by
 * jx_xcp_event. Anything else answers ERR_CMD_UNKNOWN.
 *
 * Its memory is the controller's segments: address (k << 16) + offset is
 * byte `offset` of segment k, address extension 0, Intel byte order. A
 * write outside a writable segment answers ERR_WRITE_PROTECTED, an address
 * outside every segment ERR_OUT_OF_RANGE.
 *
 * The deploy loop calls jx_xcp_poll before each step and jx_xcp_event
 * after it, from the loop's own thread: a value downloaded is in memory
 * before the next step reads it, never while a step runs. jx_xcp_poll
 * never blocks; it listens on 127.0.0.1 only, one master at a time.
 */
#ifndef JAXILITY_RUNTIME_XCP_H
#define JAXILITY_RUNTIME_XCP_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One region of the controller's memory the slave addresses. */
typedef struct {
    unsigned char *base;
    size_t size;
    int writable; /* non-zero: DOWNLOAD may write it (the parameters) */
} jx_xcp_segment_t;

#define JX_XCP_MAX_SEGMENTS 8

/* Listen on 127.0.0.1:port (0: any free one) over `segments`; says
 * "xcp <port>" on stderr. Returns 0, or -1 when it cannot listen or
 * the segments are not 1 to JX_XCP_MAX_SEGMENTS. */
int jx_xcp_open(int port, const jx_xcp_segment_t *segments, int n_segments);

/* Between steps: accept a master if none is connected, then answer every
 * whole command received. Never blocks. */
void jx_xcp_poll(void);

/* After a step: send the DAQ list's sample when it runs. */
void jx_xcp_event(void);

/* Close the master's connection and the listening socket. */
void jx_xcp_close(void);

#ifdef __cplusplus
}
#endif

#endif /* JAXILITY_RUNTIME_XCP_H */
