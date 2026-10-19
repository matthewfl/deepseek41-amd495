/* Capability-only probe: no checkpoint reads, writes, or persistent resources. */
#include <liburing.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    struct io_uring ring;
    int result = io_uring_queue_init(8, &ring, 0);
    if (result < 0) {
        printf("{\"status\":\"unavailable\",\"error\":\"%s\",\"errno\":%d}\n", strerror(-result), -result);
        return 1;
    }
    printf("{\"status\":\"available\",\"sq_entries\":%u,\"cq_entries\":%u}\n", ring.sq.ring_entries, ring.cq.ring_entries);
    io_uring_queue_exit(&ring);
    return 0;
}
