import requests
import json
import os


def cache_request_wrap(func, cache_file):
    """
    Wraps a function specifying a cache file. The function should be a request
    with a single argument (the thing being requested). The return of the
    request will be saved in a JSON file with the key being the argument
    requested and the value of that key will be the response. Upon new callings
    on the same key, if the key is found on the cache, it won't be requested
    but read from the file.

    Usage:
        uniprot_id2uniprot_name = cache_request_wrap(
            uniprot_id2uniprot_name, 
            'results/test_cache.json')
        uniprot_id2uniprot_name('P12345')
    """

    def wrapper(key):

        def read_cache(cache_file, key):
            """
            Returns a cached dictionary or a specific entry of that dictionary.
            Returns None if nothing found.
            """
            # Get the cached data (if exists)
            if (os.path.isfile(cache_file)
                    and os.path.getsize(cache_file) > 0):
                with open(cache_file, "r") as fh:
                    json_data = json.load(fh)
                    if key:
                        return json_data.get(key)
                    else:
                        return json_data

        def write_cache(cache_file, key, value):
            """
            Writes to a cache file to not request the webs again.
            """
            # Get the cached data (if exists)
            json_data = {}
            if os.path.isfile(cache_file):
                with open(cache_file, "r") as fh:
                    json_data = json.load(fh)

            # Write into the json
            json_data[key] = value

            # Save the json
            with open(cache_file, "w") as fh:
                json.dump(json_data, fh, sort_keys=True, indent=4)

        # Get from cache if available
        cache_response = read_cache(cache_file, key)
        if cache_response != None:
            return cache_response

        result = func(key)
        write_cache(cache_file, key, result)
        return result

    return wrapper

