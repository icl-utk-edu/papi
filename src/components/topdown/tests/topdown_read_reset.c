/*
 * Check that PAPI_read keeps the EventSet usable, that PAPI_reset starts a
 * new measurement interval, and that PAPI_start after PAPI_stop does too.
 *
 * Two phases with different profiles are used: a compute loop (part
 * Retiring, part Backend Bound) and a random pointer chase over a buffer
 * larger than the LLC (almost entirely Backend Bound).
 *
 * References, each from a new EventSet:
 *   start, chase, stop                      -> chase reference
 *   start, compute, stop                    -> compute reference
 * Then, on the EventSet that measured the compute reference:
 *   start, chase, read                      -> chase after restart
 *   reset, compute, read, stop              -> compute after reset
 *
 * If restart and reset start new intervals, each reading matches its
 * reference. If they do not, it is a mix of both phases and lands near
 * their average.
 */

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "papi.h"
#include "papi_test.h"

#define CHASE_ENTRIES (1UL << 25) /* 256 MiB of size_t */
#define CHASE_STEPS   (1UL << 22)

#define NUM_EVENTS 2

#define PAPI_CALL(call)                                                        \
do {                                                                           \
    int _status = call;                                                        \
    if (_status != PAPI_OK) {                                                  \
        test_fail(__FILE__, __LINE__, #call, _status);                         \
    }                                                                          \
} while (0)

static const char *names[NUM_EVENTS] = {
	"topdown:::TOPDOWN_RETIRING_PERC",
	"topdown:::TOPDOWN_BE_BOUND_PERC",
};

static size_t *chain;
static long long chase_usec;
volatile size_t sink;

static void __attribute__((optimize("O0"))) fib(long n)
{
	long i;
	unsigned long a = 0, b = 1;
	for (i = 0; i < n; i++)
	{
		b = b + a;
		a = b - a;
	}
	sink = (size_t)a;
}

/* Registered with atexit, because test_fail, test_skip and test_pass exit */
static void free_chain(void)
{
	free(chain);
	chain = NULL;
}

static void build_chain(void)
{
	size_t i, j, tmp;

	chain = malloc(CHASE_ENTRIES * sizeof(*chain));
	if (chain == NULL)
		test_skip(__FILE__, __LINE__, "Not enough memory for the pointer chase", 0);
	if (atexit(free_chain) != 0)
	{
		free_chain();
		test_fail(__FILE__, __LINE__, "atexit", 0);
	}

	/* Sattolo's algorithm: one random cycle through every entry */
	for (i = 0; i < CHASE_ENTRIES; i++)
		chain[i] = i;
	srand(1);
	for (i = CHASE_ENTRIES - 1; i > 0; i--)
	{
		j = (((size_t)rand() << 16) ^ (size_t)rand()) % i;
		tmp = chain[i];
		chain[i] = chain[j];
		chain[j] = tmp;
	}
}

static void chase(void)
{
	size_t i, p = 0;
	long long t0 = PAPI_get_real_usec();
	for (i = 0; i < CHASE_STEPS; i++)
		p = chain[p];
	sink = p;
	chase_usec = PAPI_get_real_usec() - t0;
}

/* Run the compute loop for about as long as the chase took */
static void compute(void)
{
	long iterations = 100000;
	long long t0 = PAPI_get_real_usec();
	do
		fib(iterations);
	while (PAPI_get_real_usec() - t0 < chase_usec);
}

static int count_perf_event_fds(void)
{
	struct dirent *entry;
	int count = 0;
	char target[sizeof("anon_inode:[perf_event]")];

	DIR *fds = opendir("/proc/self/fd");
	if (fds == NULL)
		test_skip(__FILE__, __LINE__, "Cannot inspect /proc/self/fd", 0);

	while ((entry = readdir(fds)) != NULL)
	{
		/* "." and ".." are directories, so readlinkat fails on them */
		if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0)
			continue;

		ssize_t length = readlinkat(dirfd(fds), entry->d_name, target, sizeof(target));
		if (length == -1)
		{
			closedir(fds);
			test_fail(__FILE__, __LINE__, "readlinkat", PAPI_ESYS);
		}
		if (length == (ssize_t)(sizeof(target) - 1) &&
		    memcmp(target, "anon_inode:[perf_event]", length) == 0)
			count++;
	}

	closedir(fds);
	return count;
}

/* Check the descriptor lifetime before interpreting any sampled values. */
static void check_descriptor_lifetime(void)
{
	int initial = count_perf_event_fds();
	int i, es = PAPI_NULL;
	long long raw[NUM_EVENTS];

	PAPI_CALL(PAPI_create_eventset(&es));
	for (i = 0; i < NUM_EVENTS; i++)
		PAPI_CALL(PAPI_add_named_event(es, names[i]));

	PAPI_CALL(PAPI_start(es));
	int active = count_perf_event_fds();
	if (active != initial + 2)
		test_fail(__FILE__, __LINE__, "TopDown did not open SLOTS and PERF_METRICS", 0);
	PAPI_CALL(PAPI_read(es, raw));
	if (count_perf_event_fds() != active)
		test_fail(__FILE__, __LINE__, "PAPI_read closed TopDown descriptors", 0);
	PAPI_CALL(PAPI_stop(es, raw));
	if (count_perf_event_fds() != active)
		test_fail(__FILE__, __LINE__, "PAPI_stop closed TopDown descriptors", 0);
	PAPI_CALL(PAPI_cleanup_eventset(es));
	PAPI_CALL(PAPI_destroy_eventset(&es));
	if (count_perf_event_fds() != initial)
		test_fail(__FILE__, __LINE__, "EventSet cleanup leaked TopDown descriptors", 0);
}

/* Fail if the reading is not closer to its reference than to the average
 * of both phases. */
static void expect(const double *got, const double *ref, const double *other,
		   const char *msg)
{
	int i;
	double mix, to_ref, to_mix;

	for (i = 0; i < NUM_EVENTS; i++)
	{
		mix = (ref[i] + other[i]) / 2.0;
		to_ref = got[i] > ref[i] ? got[i] - ref[i] : ref[i] - got[i];
		to_mix = got[i] > mix ? got[i] - mix : mix - got[i];
		if (to_ref >= to_mix)
			test_fail(__FILE__, __LINE__, msg, 0);
	}
}

int main(int argc, char **argv)
{
	int i, quiet, retval, cid, es = PAPI_NULL;
	const PAPI_component_info_t *cmpinfo;
	long long raw[NUM_EVENTS];
	double chase_ref[NUM_EVENTS], comp_ref[NUM_EVENTS];
	double chase_restart[NUM_EVENTS], comp_reset[NUM_EVENTS];

	quiet = tests_quiet(argc, argv);

	retval = PAPI_library_init(PAPI_VER_CURRENT);
	if (retval != PAPI_VER_CURRENT)
		test_fail(__FILE__, __LINE__, "PAPI_library_init", retval);

	/* Skip only if this machine has no usable topdown component. Once it is
	 * there, every PAPI call has to succeed. */
	cid = PAPI_get_component_index("topdown");
	if (cid < 0)
		test_skip(__FILE__, __LINE__, "Topdown component not found", cid);
	cmpinfo = PAPI_get_component_info(cid);
	if (cmpinfo == NULL)
		test_fail(__FILE__, __LINE__, "PAPI_get_component_info", 0);
	if (cmpinfo->disabled)
		test_skip(__FILE__, __LINE__, "Topdown component is disabled", cmpinfo->disabled);

	check_descriptor_lifetime();
	build_chain();

	PAPI_CALL(PAPI_create_eventset(&es));
	for (i = 0; i < NUM_EVENTS; i++)
		PAPI_CALL(PAPI_add_named_event(es, names[i]));
	PAPI_CALL(PAPI_start(es));
	chase();
	PAPI_CALL(PAPI_stop(es, raw));
	memcpy(chase_ref, raw, NUM_EVENTS * sizeof(double));
	PAPI_CALL(PAPI_cleanup_eventset(es));
	PAPI_CALL(PAPI_destroy_eventset(&es));

	PAPI_CALL(PAPI_create_eventset(&es));
	for (i = 0; i < NUM_EVENTS; i++)
		PAPI_CALL(PAPI_add_named_event(es, names[i]));
	PAPI_CALL(PAPI_start(es));
	compute();
	PAPI_CALL(PAPI_stop(es, raw));
	memcpy(comp_ref, raw, NUM_EVENTS * sizeof(double));

	PAPI_CALL(PAPI_start(es));
	chase();
	PAPI_CALL(PAPI_read(es, raw));
	memcpy(chase_restart, raw, NUM_EVENTS * sizeof(double));

	PAPI_CALL(PAPI_reset(es));
	compute();
	PAPI_CALL(PAPI_read(es, raw));
	memcpy(comp_reset, raw, NUM_EVENTS * sizeof(double));
	PAPI_CALL(PAPI_stop(es, raw));
	PAPI_CALL(PAPI_cleanup_eventset(es));
	PAPI_CALL(PAPI_destroy_eventset(&es));

	if (!quiet)
	{
		printf("                        Retiring  BE Bound\n");
		printf("chase reference         %6.1lf%%   %6.1lf%%\n", chase_ref[0], chase_ref[1]);
		printf("compute reference       %6.1lf%%   %6.1lf%%\n", comp_ref[0], comp_ref[1]);
		printf("chase after restart     %6.1lf%%   %6.1lf%%\n", chase_restart[0], chase_restart[1]);
		printf("compute after reset     %6.1lf%%   %6.1lf%%\n", comp_reset[0], comp_reset[1]);
	}

	if (comp_ref[0] - chase_ref[0] < 10.0)
		test_skip(__FILE__, __LINE__,
			"Compute and chase phases are too similar to check restart and reset", 0);

	expect(chase_restart, chase_ref, comp_ref,
		"PAPI_start after PAPI_stop did not start a new measurement interval");
	expect(comp_reset, comp_ref, chase_ref,
		"PAPI_reset did not start a new measurement interval");

	test_pass(__FILE__);
	return 0;
}
